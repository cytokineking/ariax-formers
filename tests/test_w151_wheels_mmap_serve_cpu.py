# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU unit tests for Track W15.1-A:
  - True torch/csrc/stable + Python Limited API (ABI3) bridge
  - Honest multi-Torch wheel packaging & strict fake-ABI3 ELF rejection
  - Exact manifest lookup + stable_abi3 fallback + nvcc-free bridge compile
  - Content-addressed persistent disk mmap SlabDiskCache
  - Lightweight AF_UNIX AriaxServeDaemon/Client + CLI cache/serve wiring
  - Zero eager torch/jax/numpy imports
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import types
import zipfile

import numpy as np
import pytest

from ariax_formers import cli, serve as afm_serve
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import slab_disk_cache as sdc
from ariax_formers.torch import build as torch_build

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import build_wheel  # noqa: E402

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_minimal_elf64_so(
    *,
    soname: str,
    rpath: str | None = "$ORIGIN",
    needed: tuple[str, ...] = (),
) -> bytes:
    """Construct a valid minimal ELF64 PT_LOAD + PT_DYNAMIC image for stdlib audit."""
    strtab = bytearray(b"\x00")

    def _add_str(s: str) -> int:
        idx = len(strtab)
        strtab.extend(s.encode("utf-8") + b"\x00")
        return idx

    dyn_entries: list[tuple[int, int]] = []
    dyn_entries.append((14, _add_str(soname)))  # DT_SONAME
    if rpath is not None:
        dyn_entries.append((29, _add_str(rpath)))  # DT_RUNPATH
    for dep in needed:
        dyn_entries.append((1, _add_str(dep)))  # DT_NEEDED
    strtab_va = 0x2000
    dyn_entries.append((5, strtab_va))  # DT_STRTAB
    dyn_entries.append((10, len(strtab)))  # DT_STRSZ
    dyn_entries.append((0, 0))  # DT_NULL

    dyn_bytes = b"".join(struct.pack("<qQ", t, v) for t, v in dyn_entries)

    ehdr_size = 64
    phdr_size = 56
    phnum = 2
    dyn_off = 0x1000
    strtab_off = 0x2000
    total_size = strtab_off + len(strtab)

    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 3, 62, 1, 0, ehdr_size, 0, 0, ehdr_size, phdr_size, phnum, 0, 0, 0)

    ph_load = struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, total_size, total_size, 0x1000)
    ph_dyn = struct.pack("<IIQQQQQQ", 2, 6, dyn_off, dyn_off, dyn_off, len(dyn_bytes), len(dyn_bytes), 8)

    buf = bytearray(total_size)
    buf[0:ehdr_size] = ehdr
    buf[ehdr_size : ehdr_size + phdr_size] = ph_load
    buf[ehdr_size + phdr_size : ehdr_size + 2 * phdr_size] = ph_dyn
    buf[dyn_off : dyn_off + len(dyn_bytes)] = dyn_bytes
    buf[strtab_off : strtab_off + len(strtab)] = strtab
    return bytes(buf)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. True torch/csrc/stable ABI3 bridge compile, symbol audit, & live load
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_stable_abi3_bridge_werror_compile_and_zero_python_torch_coupling(tmp_path: Path):
    import sysconfig
    from torch.utils import cpp_extension

    src = REPO_ROOT / "csrc" / "torch_ext" / "afm_torch_stable_abi3.cpp"
    text = src.read_text(encoding="utf-8")
    code_lines = [
        ln for ln in text.splitlines()
        if not ln.lstrip().startswith(("//", "/*", "*"))
    ]
    code_only = "\n".join(code_lines)
    assert "pybind11" not in code_only.lower()
    assert "torch/extension.h" not in code_only
    assert "Py_LIMITED_API 0x030a0000" in text
    assert "STABLE_TORCH_LIBRARY(ariax_formers_stable" in text

    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    py_inc = sysconfig.get_path("include")
    assert py_inc and (Path(py_inc) / "Python.h").is_file()
    torch_incs = []
    for inc in cpp_extension.include_paths(device_type="cpu"):
        torch_incs.extend(["-isystem", str(inc)])

    obj = tmp_path / "afm_torch_stable_abi3.o"
    compile_cmd = [
        cxx,
        "-std=c++20",
        "-fPIC",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DPy_LIMITED_API=0x030a0000",
        f"-I{REPO_ROOT / 'csrc' / 'core'}",
        "-isystem",
        py_inc,
        *torch_incs,
        "-c",
        str(src),
        "-o",
        str(obj),
    ]
    res = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Compile failed:\n{res.stderr}"

    nm = shutil.which("nm")
    if nm:
        nm_res = subprocess.run([nm, str(obj)], capture_output=True, text=True, check=True)
        low = nm_res.stdout.lower()
        assert "pybind11" not in low
        assert "libtorch_python" not in low
        assert "torch_python" not in low
        assert "PyInit_afm_torch_stable_abi3" in nm_res.stdout
        assert "afm_torch_stable_ipa_fwd" in nm_res.stdout
        assert "afm_torch_stable_edge_knn_build" in nm_res.stdout
        assert "afm_torch_stable_mpnn_sample_fwd" in nm_res.stdout

    # Link into a live shared library on Darwin/Linux and execute through torch.ops.
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    so_path = tmp_path / "libariax_formers_torch_ext_stable_abi3.so"
    if sys.platform == "darwin":
        link_cmd = [
            cxx,
            "-std=c++20",
            "-dynamiclib",
            "-fPIC",
            str(obj),
            "-undefined",
            "dynamic_lookup",
            f"-L{torch_lib}",
            f"-Wl,-rpath,{torch_lib}",
            "-ltorch_cpu",
            "-o",
            str(so_path),
        ]
    else:
        link_cmd = [
            cxx,
            "-std=c++20",
            "-shared",
            "-fPIC",
            f"-Wl,-soname,{so_path.name}",
            "-Wl,-rpath,$ORIGIN",
            str(obj),
            f"-L{torch_lib}",
            "-ltorch_cpu",
            "-o",
            str(so_path),
        ]
    lres = subprocess.run(link_cmd, capture_output=True, text=True)
    assert lres.returncode == 0, f"Link failed:\n{lres.stderr}"

    if sys.platform == "darwin" and shutil.which("otool"):
        ot = subprocess.run(["otool", "-L", str(so_path)], capture_output=True, text=True, check=True)
        assert "libtorch_python" not in ot.stdout
        assert "libpython3." not in ot.stdout
    elif sys.platform.startswith("linux"):
        spec = build_wheel.BinaryArtifactSpec(
            filename=so_path.name,
            expected_soname=so_path.name,
            kind="torch_ext_stable_abi3",
            require_origin_rpath=False,
            abi_stable=True,
        )
        assert build_wheel.audit_elf_hygiene(so_path, spec).ok

    spec_mod = importlib.util.spec_from_file_location("afm_torch_stable_abi3", str(so_path))
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    info = mod.abi_info()
    assert info["bridge"] == "torch_stable_abi3"
    assert info["py_limited_api"] == 0x030A0000
    assert info["has_cuda"] is False
    assert info["mpnn_sample_args_bytes"] == 184
    assert mod.core_api_version() == 0
    assert mod.core_compiled_arch_id() == 0
    assert torch.ops.ariax_formers_stable.core_version() == 0
    t = torch.zeros(4, dtype=torch.float32)
    assert torch.ops.ariax_formers_stable.tensor_data_ptr(t) == t.data_ptr()

    # Null pointer raises ValueError; invalid struct_bytes returns INVALID_ARG (1).
    with pytest.raises(ValueError):
        mod.dispatch_raw_ptr("afm_ipa_fwd", 0)
    bad_buf = bytearray(248)
    arr = np.frombuffer(bad_buf, dtype=np.uint8)
    rc_bad = mod.dispatch_raw_ptr("afm_ipa_fwd", int(arr.ctypes.data))
    assert rc_bad == 1  # AFM_IPA_ERR_INVALID_ARG


# ---------------------------------------------------------------------------
# 2. Honest multi-Torch wheel manifest & fake-ABI3 ELF rejection
# ---------------------------------------------------------------------------

def test_build_wheel_honest_multi_torch_and_fake_abi3_rejection(tmp_path: Path):
    # Fake-ABI3 rejection on BOTH stable_abi3 and legacy abi3 filenames.
    for abi3_name, kind in (
        (build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME, "torch_ext_stable_abi3"),
        (build_wheel.TORCH_EXT_ABI3_SO_NAME, "torch_ext"),
    ):
        for bad_dep in ("libtorch_python.so", "libpython3.12.so.1.0"):
            fake = tmp_path / f"fake_{abi3_name}_{bad_dep}.so"
            fake.write_bytes(_make_minimal_elf64_so(soname=abi3_name, rpath="$ORIGIN", needed=(bad_dep,)))
            spec = build_wheel.BinaryArtifactSpec(
                filename=abi3_name,
                expected_soname=abi3_name,
                kind=kind,
                abi_stable=True,
            )
            audit = build_wheel.audit_elf_hygiene(fake, spec, strict_elf=True)
            assert not audit.ok, f"Expected fake ABI3 rejection for {abi3_name} needing {bad_dep}"
            assert any(bad_dep in iss for iss in audit.issues)

    # True stable_abi3 ELF with only libtorch_cpu.so + libc++.so passes strictly.
    clean_stable = _make_minimal_elf64_so(
        soname=build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME,
        rpath="$ORIGIN",
        needed=("libtorch_cpu.so", "libstdc++.so.6"),
    )
    stable_path = tmp_path / build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME
    stable_path.write_bytes(clean_stable)
    stable_spec = build_wheel.BinaryArtifactSpec(
        filename=build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME,
        expected_soname=build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME,
        kind="torch_ext_stable_abi3",
        abi_stable=True,
    )
    assert build_wheel.audit_elf_hygiene(stable_path, stable_spec, strict_elf=True).ok

    # Honest multi-Torch bridges ARE allowed to depend on libtorch_python.so.
    t210_name = build_wheel.torch_bridge_so_name("2_10", "cu128_cp312")
    t216_name = build_wheel.torch_bridge_so_name("2_16", "cu130_cp312")
    libs_dir = tmp_path / "libs"
    libs_dir.mkdir()
    for arch in ("sm90a", "sm120a"):
        cname = build_wheel.core_so_name(arch)
        (libs_dir / cname).write_bytes(_make_minimal_elf64_so(soname=cname, rpath="$ORIGIN", needed=("libc.so.6",)))
    (libs_dir / build_wheel.JAX_FFI_SO_NAME).write_bytes(
        _make_minimal_elf64_so(soname=build_wheel.JAX_FFI_SO_NAME, rpath="$ORIGIN", needed=("libc.so.6",))
    )
    (libs_dir / build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME).write_bytes(clean_stable)
    (libs_dir / t210_name).write_bytes(
        _make_minimal_elf64_so(soname=t210_name, rpath="$ORIGIN", needed=("libtorch_python.so", "libtorch_cpu.so"))
    )
    (libs_dir / t216_name).write_bytes(
        _make_minimal_elf64_so(soname=t216_name, rpath="$ORIGIN", needed=("libtorch_python.so", "libtorch_cpu.so"))
    )

    out_dir = tmp_path / "dist"
    manifest = build_wheel.build_wheel(
        repo_root=REPO_ROOT,
        libs_dir=libs_dir,
        output_dir=out_dir,
        arches=("sm90a", "sm120a"),
        torch_bridges=[
            {
                "filename": t210_name,
                "torch_version": "2.10.0",
                "torch_abi_tag": "cu128_cp312",
                "python_abi": "cp312",
                "cuda_major": "12",
            },
            {
                "filename": t216_name,
                "torch_version": "2.16.0",
                "torch_abi_tag": "cu130_cp312",
                "python_abi": "cp312",
                "cuda_major": "13",
            },
        ],
        strict_elf=True,
    )
    assert manifest["ok"] is True
    assert manifest["missing_binaries"] == []
    # Deprecated fake-ABI3 name must NOT be required or emitted when honest bridges exist.
    emitted_names = [b["filename"] for b in manifest["binaries"] if b["present"]]
    assert build_wheel.TORCH_EXT_ABI3_SO_NAME not in emitted_names
    assert build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME in emitted_names
    assert t210_name in emitted_names
    assert t216_name in emitted_names

    with zipfile.ZipFile(manifest["wheel_path"], "r") as zf:
        inner_manifest = json.loads(zf.read("ariax_formers/_lib/manifest.json").decode("utf-8"))
    by_name = {b["filename"]: b for b in inner_manifest["binaries"]}
    assert by_name[t210_name]["torch_version"] == "2.10.0"
    assert by_name[t210_name]["torch_abi_tag"] == "cu128_cp312"
    assert by_name[t210_name]["python_abi"] == "cp312"
    assert by_name[t210_name]["cuda_major"] == "12"
    assert by_name[t210_name]["abi_stable"] is False
    assert by_name[t216_name]["torch_version"] == "2.16.0"
    assert by_name[t216_name]["cuda_major"] == "13"
    assert by_name[build_wheel.TORCH_EXT_STABLE_ABI3_SO_NAME]["abi_stable"] is True

    # Reject falsely labeling a version-coupled bridge as abi3.
    with pytest.raises(ValueError, match="MUST NOT|must NOT"):
        build_wheel._normalize_torch_bridge_entry(
            {"filename": build_wheel.TORCH_EXT_ABI3_SO_NAME, "torch_version": "2.16.0"}
        )


def test_torch_build_exact_manifest_lookup_stable_abi3_and_no_nvcc_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lib_dir = tmp_path / "_lib"
    lib_dir.mkdir()
    core_name = "libariax_formers_core_sm120a.so.3"
    t210_name = torch_build.honest_torch_ext_filename("2_10_0", "cu128_cp312")
    t216_name = torch_build.honest_torch_ext_filename("2_16_0", "cu130_cp312")
    stable_name = "libariax_formers_torch_ext_stable_abi3.so"

    payloads = {
        core_name: b"core-sm120a",
        t210_name: b"bridge-210",
        t216_name: b"bridge-216",
        stable_name: b"bridge-stable-abi3",
    }
    for fn, data in payloads.items():
        (lib_dir / fn).write_bytes(data)

    manifest = {
        "schema": "ariax_formers.wheel_manifest.v1",
        "name": "ariax-formers",
        "version": "0.1.0",
        "arches": ["sm120a"],
        "binaries": [
            {
                "filename": core_name,
                "expected_soname": core_name,
                "kind": "core",
                "arch_tag": "sm120a",
                "sha256": _sha256_bytes(payloads[core_name]),
            },
            {
                "filename": t210_name,
                "expected_soname": t210_name,
                "kind": "torch_ext",
                "short_torch_ver": "2_10_0",
                "torch_abi_tag": "torch:2.10.0|cxx11:1|cuda:12.8|py:3.12",
                "python_abi": "cp312",
                "cuda_major": "12",
                "abi_version": 1,
                "sha256": _sha256_bytes(payloads[t210_name]),
            },
            {
                "filename": t216_name,
                "expected_soname": t216_name,
                "kind": "torch_ext",
                "short_torch_ver": "2_16_0",
                "torch_abi_tag": "torch:2.16.0|cxx11:1|cuda:13.0|py:3.12",
                "python_abi": "cp312",
                "cuda_major": "13",
                "abi_version": 1,
                "sha256": _sha256_bytes(payloads[t216_name]),
            },
            {
                "filename": stable_name,
                "expected_soname": stable_name,
                "kind": "torch_ext_stable_abi3",
                "abi_stable": True,
                "abi_version": 1,
                "sha256": _sha256_bytes(payloads[stable_name]),
            },
        ],
    }
    (lib_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 1) Exact match picks t216 over t210 and stable_abi3.
    core, ext = torch_build._find_packaged_wheel_binaries(
        "sm120a",
        short_ver="2_16_0",
        torch_abi_tag="torch:2.16.0|cxx11:1|cuda:13.0|py:3.12",
        python_abi="cp312",
        cuda_major="13",
        torch_version="2.16.0",
        lib_dir=lib_dir,
    )
    assert core == lib_dir / core_name
    assert ext == lib_dir / t216_name

    # 2) Different Torch 2.14.0 falls back to true stable_abi3.
    core, ext = torch_build._find_packaged_wheel_binaries(
        "sm120a",
        short_ver="2_14_0",
        torch_abi_tag="torch:2.14.0|cxx11:1|cuda:12.8|py:3.12",
        python_abi="cp312",
        cuda_major="12",
        torch_version="2.14.0",
        lib_dir=lib_dir,
    )
    assert core == lib_dir / core_name
    assert ext == lib_dir / stable_name

    # 3) Older Torch 2.8.0 rejects stable_abi3 (requires >= 2.10), returns (core, None).
    core, ext = torch_build._find_packaged_wheel_binaries(
        "sm120a",
        short_ver="2_8_0",
        torch_abi_tag="torch:2.8.0|cxx11:1|cuda:12.4|py:3.12",
        python_abi="cp312",
        cuda_major="12",
        torch_version="2.8.0",
        lib_dir=lib_dir,
    )
    assert core == lib_dir / core_name
    assert ext is None

    # 4) Fast nvcc-free bridge compile uses host cxx ONLY and never invokes nvcc.
    called_cmds: list[list[str]] = []
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(torch_build, "torch_cache_dir", lambda sub="torch_ext": cache_dir)
    monkeypatch.setattr(torch_build, "find_host_cxx", lambda: "/usr/bin/g++")
    monkeypatch.setattr(torch_build, "_compiler_abi_tag", lambda c: "g++ stub")
    monkeypatch.setattr(
        torch_build,
        "get_torch_abi_tag",
        lambda: ("2_15_0", "torch:2.15.0|cxx11:1|cuda:12.8|py:3.12"),
    )
    monkeypatch.setattr(torch_build, "_torch_include_flags", lambda: ["-isystem", str(tmp_path)])
    monkeypatch.setattr(torch_build, "_torch_compile_flags", lambda has_cuda, module_name: ["-std=c++20"])
    monkeypatch.setattr(
        torch_build,
        "torch_ext_link_command",
        lambda cxx, objs, out_so, **kw: [cxx, *objs, str(kw["core_so_path"]), "-o", str(out_so)],
    )

    def _fake_run(cmd, capture_output=True, text=True, check=False):
        called_cmds.append(list(cmd))
        assert "nvcc" not in Path(cmd[0]).name.lower()
        if "-o" in cmd:
            out_file = Path(cmd[cmd.index("-o") + 1])
            out_file.write_bytes(b"built-no-nvcc")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(torch_build.subprocess, "run", _fake_run)
    built = torch_build.compile_torch_bridge_no_nvcc(
        lib_dir / core_name,
        arch_tag="sm120a",
        has_cuda=False,
        force=True,
    )
    assert built.is_file()
    assert len(called_cmds) == 2  # compile + link via g++, zero nvcc!
    assert all("nvcc" not in c[0].lower() for c in called_cmds)


# ---------------------------------------------------------------------------
# 3. Persistent disk mmap SlabDiskCache
# ---------------------------------------------------------------------------

def test_slab_disk_cache_atomic_mmap_invalidation_corruption_and_lru(tmp_path: Path):
    cache_dir = tmp_path / "slabs"
    raw1 = bytes(np.arange(0, 16384, dtype=np.uint32).view(np.uint8))
    raw2 = bytes((np.arange(0, 16384, dtype=np.uint32) + 7).view(np.uint8))
    raw3 = bytes((np.arange(0, 16384, dtype=np.uint32) + 99).view(np.uint8))

    fp1 = sdc.compute_weight_fingerprint([("w", (16384,), "uint32", raw1)])
    # Flipping a single byte in the middle invalidates fingerprint.
    mid_flipped = bytearray(raw1)
    mid_flipped[len(mid_flipped) // 2] ^= 0xFF
    fp1_mid = sdc.compute_weight_fingerprint([("w", (16384,), "uint32", mid_flipped)])
    assert fp1 != fp1_mid

    k1 = sdc.SlabCacheKey("sm120a", 3, "boltz2", sdc.compute_config_hash({"L": 128}), fp1)
    k2 = sdc.SlabCacheKey("sm120a", 3, "boltz2", sdc.compute_config_hash({"L": 256}), fp1)
    k3 = sdc.SlabCacheKey("sm120a", 3, "protenix", sdc.compute_config_hash({"L": 128}), fp1)

    slab_bytes = len(raw1)
    cache = sdc.SlabDiskCache(cache_dir, max_bytes=2 * slab_bytes)
    assert cache.get(k1) is None

    p1 = cache.put(k1, raw1, metadata={"model": "boltz2", "L": 128})
    assert p1 is not None and p1.is_file()
    assert not list(cache_dir.glob("*.tmp"))

    # Zero-copy mmap read via memoryview, numpy, and torch.
    with cache.get(k1) as h1:
        assert h1 is not None
        assert bytes(h1.memoryview()) == raw1
        assert h1.metadata["L"] == 128
        arr = h1.to_numpy(dtype=np.uint32)
        assert arr.shape == (16384,)
        assert int(arr[123]) == 123
        if HAS_TORCH:
            t = h1.to_torch(dtype=torch.uint8)
            assert t.numel() == len(raw1)
            del t
        del arr

    # Different config hash misses cleanly.
    assert cache.get(k2) is None

    # LRU: put k2 (now [k1, k2] full), touch k1 (now [k2, k1]), put k3 -> evicts k2, keeps k1 & k3!
    assert cache.put(k2, raw2) is not None
    with cache.get(k1) as h1_touch:
        assert h1_touch is not None
    assert cache.put(k3, raw3) is not None
    assert cache.get(k2) is None
    assert cache.contains(k1)
    assert cache.contains(k3)
    st = cache.stats()
    assert st["entry_count"] == 2
    assert st["evictions"] >= 1
    assert st["total_bytes"] == 2 * slab_bytes

    # Oversized single slab is rejected cleanly without deleting existing entries.
    huge = sdc.SlabCacheKey("sm120a", 3, "big", "cfg", "fp")
    assert cache.put(huge, b"x" * (3 * slab_bytes)) is None
    assert cache.contains(k1) and cache.contains(k3)

    # Corruption rejection: bit-flip on disk deletes corrupt slab & returns None.
    corrupt_path = cache_dir / f"{k3.digest()}.slab"
    buf = bytearray(corrupt_path.read_bytes())
    buf[17] ^= 0x01
    corrupt_path.write_bytes(bytes(buf))
    assert cache.get(k3) is None
    assert not corrupt_path.exists()
    assert cache.stats()["corrupt_rejections"] == 1

    # Clear removes remaining entries.
    clr = cache.clear()
    assert clr["removed_entries"] == 1
    assert cache.stats()["entry_count"] == 0


# ---------------------------------------------------------------------------
# 4. AriaxServeDaemon + AriaxServeClient + CLI serve/cache + backends.py
# ---------------------------------------------------------------------------

def test_ariax_serve_daemon_warm_reuse_chmod_and_cli(monkeypatch: pytest.MonkeyPatch, capsys):
    # Use /tmp short path to stay well under macOS 104-byte AF_UNIX path limit.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="afm_srv_") as td:
        sock_path = Path(td) / "worker.sock"
        loads = 0
        unloads = 0

        def _loader(load_args):
            nonlocal loads
            loads += 1
            return {"scale": load_args.get("scale", 2)}

        def _runner(model, payload):
            return {"y": payload["x"] * model["scale"]}

        def _unloader(_model):
            nonlocal unloads
            unloads += 1

        monkeypatch.setenv("AFM_DISABLE", "1")
        daemon = afm_serve.AriaxServeDaemon(socket_path=sock_path, idle_timeout=5.0, activate_afm=True)
        daemon.register_handler("toy", _loader, _runner, _unloader)
        daemon.start_background()
        try:
            mode = stat.S_IMODE(os.stat(sock_path).st_mode)
            assert mode == 0o600, f"Expected chmod 0600, got {oct(mode)}"

            client = afm_serve.AriaxServeClient(sock_path)
            st0 = client.status()
            assert st0["afm_disabled"] is True
            assert st0["afm_activated"] is False
            assert "toy" in st0["handlers"]

            r1 = client.predict("toy", {"x": 3}, load_args={"scale": 5})
            r2 = client.predict("toy", {"x": 7}, load_args={"scale": 5})
            r3 = client.predict("toy", {"x": 9}, load_args={"scale": 5})
            assert loads == 1
            assert r1["cache_hit"] is False and r1["output"] == {"y": 15}
            assert r2["cache_hit"] is True and r2["output"] == {"y": 35}
            assert r3["cache_hit"] is True and r3["output"] == {"y": 45}
            assert r3["load_count"] == 1

            # CLI `serve --status --json` talks to live daemon cleanly.
            capsys.readouterr()
            assert cli.main(["serve", "--socket", str(sock_path), "--status", "--json"]) == 0
            cli_st = json.loads(capsys.readouterr().out)
            assert cli_st["running"] is True
            assert cli_st["predict_calls"] == 3

            # Unload clears warm model; next predict reloads once.
            u_res = client.unload("toy")
            assert u_res["unloaded"] == ["toy"]
            assert unloads == 1
            r4 = client.predict("toy", {"x": 2}, load_args={"scale": 4})
            assert loads == 2 and r4["cache_hit"] is False and r4["output"] == {"y": 8}

            # CLI `serve --stop --json` shuts down cleanly and removes socket.
            capsys.readouterr()
            assert cli.main(["serve", "--socket", str(sock_path), "--stop", "--json"]) == 0
            cli_stop = json.loads(capsys.readouterr().out)
            assert cli_stop["stopped"] is True
        finally:
            daemon.shutdown()
        assert not sock_path.exists()

        # Idle-timeout auto-shutdown works without explicit stop.
        idle_sock = Path(td) / "idle.sock"
        idle_daemon = afm_serve.AriaxServeDaemon(socket_path=idle_sock, idle_timeout=0.25, activate_afm=False)
        idle_daemon.start_background()
        assert idle_sock.exists()
        deadline = time.monotonic() + 3.0
        while idle_sock.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        idle_daemon.shutdown()
        assert not idle_sock.exists()


def test_cli_cache_status_and_clear_and_backends_esmfold2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    # Verify esmfold2 probe module added in CANONICAL_TOOLS.
    ef2_rows = [row for row in afm_backends.CANONICAL_TOOLS if row[0] == "esmfold2"]
    assert len(ef2_rows) == 1
    assert "transformers.models.esmfold2.modeling_esmfold2" in ef2_rows[0][1]

    # Populate synthetic kernel DSO cache + slab cache and exercise CLI cache status/clear.
    fake_cache = tmp_path / "afm_cache"
    (fake_cache / "cuda_trunk").mkdir(parents=True)
    (fake_cache / "cuda_trunk" / "libariax_formers_core_sm120a_deadbeef01234567.so").write_bytes(b"core")
    slab_dir = tmp_path / "slabs"
    sc = sdc.SlabDiskCache(slab_dir)
    key = sdc.SlabCacheKey("sm120a", 3, "boltz2", "cfg", "fp")
    sc.put(key, b"slab-bytes-1234")
    monkeypatch.setenv("AFM_CACHE_DIR", str(fake_cache))
    monkeypatch.setenv("AFM_SLAB_CACHE_DIR", str(slab_dir))

    capsys.readouterr()
    assert cli.main(["cache", "status", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["kernel_cache"]["total_files"] == 1
    assert st["slab_cache"]["entry_count"] == 1
    assert st["slab_cache"]["enabled"] is True

    capsys.readouterr()
    assert cli.main(["cache", "clear", "--json"]) == 0
    clr = json.loads(capsys.readouterr().out)
    assert clr["kernel_cache"]["removed_files"] == 1
    assert clr["slab_cache"]["removed_entries"] == 1

    capsys.readouterr()
    assert cli.main(["cache", "status", "--json"]) == 0
    st2 = json.loads(capsys.readouterr().out)
    assert st2["kernel_cache"]["total_files"] == 0
    assert st2["slab_cache"]["entry_count"] == 0


def test_zero_eager_torch_jax_numpy_imports():
    env = dict(os.environ)
    py_dir = str(REPO_ROOT / "python")
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != py_dir]
    env["PYTHONPATH"] = os.pathsep.join([py_dir, *parts])
    code = (
        "import sys; "
        "import ariax_formers, ariax_formers.core.slab_disk_cache, ariax_formers.serve, ariax_formers.cli; "
        "bad = [m for m in ('torch', 'jax', 'jaxlib', 'numpy') if m in sys.modules]; "
        "assert not bad, f'Eager heavy imports: {bad}'; "
        "print('CLEAN')"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "CLEAN"


def test_multiarch_per_arch_bridges_sidecar_normalization_and_core_needed_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from ariax_formers.jax import build as jax_build

    libs_dir = tmp_path / "libs"
    libs_dir.mkdir()
    arches = ("sm89", "sm90a")
    abi_tag = "torch:2.7.1+cu128|cxx11:1|cuda:12.8|py:3.11"
    for arch in arches:
        cname = build_wheel.core_so_name(arch)
        jname = build_wheel.jax_ffi_so_name(arch)
        tname = build_wheel.torch_bridge_so_name("2_7_1", abi_tag, arch_tag=arch)
        (libs_dir / cname).write_bytes(_make_minimal_elf64_so(soname=cname, rpath="$ORIGIN", needed=("libc.so.6",)))
        (libs_dir / jname).write_bytes(_make_minimal_elf64_so(soname=jname, rpath="$ORIGIN", needed=(cname, "libc.so.6")))
        (libs_dir / tname).write_bytes(_make_minimal_elf64_so(soname=tname, rpath="$ORIGIN", needed=(cname, "libtorch_python.so")))
        (libs_dir / tname).with_suffix(".manifest.json").write_text(
            json.dumps({
                "arch": arch,
                "torch_ver": "2.7.1+cu128",
                "short_torch_ver": "2_7_1",
                "torch_abi_tag": abi_tag,
                "python_tag": "3.11",
                "cuda_ver": "12.8",
            }),
            encoding="utf-8",
        )

    manifest = build_wheel.build_wheel(
        repo_root=REPO_ROOT,
        libs_dir=libs_dir,
        output_dir=tmp_path / "dist",
        arches=arches,
        python_tag="cp311",
        abi_tag="cp311",
        strict_elf=True,
    )
    assert manifest["ok"] is True
    assert manifest["missing_binaries"] == []

    # Extract _lib and verify both JAX and Torch resolvers select the exact arch-matched bridge.
    unpack_dir = tmp_path / "unpacked"
    with zipfile.ZipFile(manifest["wheel_path"], "r") as zf:
        zf.extractall(unpack_dir)
    pkg_lib = unpack_dir / "ariax_formers" / "_lib"
    monkeypatch.setattr(jax_build, "_PACKAGED_LIB_DIR", pkg_lib)
    for arch in arches:
        pair = jax_build.prebuilt_trunk_libs(arch)
        assert pair is not None
        assert pair[0].name == build_wheel.core_so_name(arch)
        assert pair[1].name == build_wheel.jax_ffi_so_name(arch)
        cpath, epath = torch_build._find_packaged_wheel_binaries(
            arch, short_ver="2_7_1", torch_abi_tag=abi_tag, lib_dir=pkg_lib, include_stable_abi3=False
        )
        assert cpath is not None and cpath.name == build_wheel.core_so_name(arch)
        assert epath is not None and epath.name == torch_build.honest_torch_ext_filename("2_7_1", abi_tag, arch_tag=arch)

    # Reject both cross-arch core DT_NEEDED mismatch and digest-suffixed core DT_NEEDED.
    bad_arch = tmp_path / build_wheel.jax_ffi_so_name("sm89")
    bad_arch.write_bytes(
        _make_minimal_elf64_so(soname=bad_arch.name, rpath="$ORIGIN", needed=(build_wheel.core_so_name("sm90a"),))
    )
    spec_89 = build_wheel.BinaryArtifactSpec(bad_arch.name, bad_arch.name, "jax_ffi", arch_tag="sm89")
    audit_bad = build_wheel.audit_elf_hygiene(bad_arch, spec_89, strict_elf=True)
    assert not audit_bad.ok and any("arch mismatch" in i for i in audit_bad.issues)

    bad_digest = tmp_path / "libariax_formers_jax_ffi_sm89_digest.so"
    bad_digest.write_bytes(
        _make_minimal_elf64_so(
            soname=bad_arch.name, rpath="$ORIGIN", needed=("libariax_formers_core_sm89_deadbeef01234567.so.3",)
        )
    )
    audit_dig = build_wheel.audit_elf_hygiene(bad_digest, spec_89, strict_elf=True)
    assert not audit_dig.ok and any("Non-canonical core DT_NEEDED" in i for i in audit_dig.issues)

    # Filename-only arch-qualified bridge strips _<arch> from inferred torch_abi_tag.
    inferred = build_wheel._normalize_torch_bridge_entry(
        {"filename": "libariax_formers_torch_ext_torch2_7_1_cu128_cp311_sm89.so"}
    )
    assert inferred.arch_tag == "sm89" and inferred.torch_abi_tag == "cu128_cp311"
