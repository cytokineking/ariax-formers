# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Split C++20 host + parallel C++17 nvcc builder and ctypes planner interface for native CUDA trunk."""
from __future__ import annotations

import concurrent.futures
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Sequence

from ariax_formers.core import _wheel
from ariax_formers.core.paths import csrc_root as _afm_csrc_root, find_csrc_root as _afm_find_csrc_root

CORE_SONAME_MAJOR = _wheel.CORE_API_VERSION
_PACKAGED_LIB_DIR = _wheel.LIB_DIR

_HEAVY_DEVICE_TU_EXACT: tuple[str, ...] = (
    "triattn_sm90a_w8_tu.cu",
    "trimul_sm90a_k2_tma_tu.cu",
    "pair_trans_sm90a_tu.cu",
    "pf_wide_diff_sm90a_tu.cu",
    "msa_diff_atom_bwd_tu.cu",
)
_HEAVY_DEVICE_TU_PREFIXES: tuple[str, ...] = (
    "triattn_sm120a_",
    "trimul_sm120a_",
)


def _lpt_tu_sort_key(item: dict[str, Any]) -> tuple[int, int, int, str]:
    src = Path(item["src"])
    name = src.name
    try:
        size = int(src.stat().st_size)
    except OSError:
        size = 0
    if item.get("kind") == "device":
        if name in _HEAVY_DEVICE_TU_EXACT:
            return (0, _HEAVY_DEVICE_TU_EXACT.index(name), -size, name)
        if name.startswith(_HEAVY_DEVICE_TU_PREFIXES):
            return (0, len(_HEAVY_DEVICE_TU_EXACT), -size, name)
        return (1, 0, -size, name)
    return (2, 0, -size, name)


def _sort_tus_lpt(to_compile: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order TUs longest-processing-time-first so multi-minute Hopper/Blackwell kernels start at t=0."""
    return sorted(to_compile, key=_lpt_tu_sort_key)


def _csrc_paths() -> dict[str, Path]:
    root = _afm_csrc_root()
    core_root = root / "core"
    abi_dir = core_root / "abi"
    core_dir = core_root / "core"
    ffi_dir = root / "jax_ffi"
    return {
        "csrc_root": root,
        "dir": core_root,
        "abi_dir": abi_dir,
        "core_dir": core_dir,
        "ffi_dir": ffi_dir,
        "version_script": abi_dir / "afm_core.ver",
        "ffi_version_script": ffi_dir / "afm_jax_ffi.ver",
    }

TC2_TRUNK_ABI_VERSION = 1
TC2_MAX_EVOFORMER_BLOCKS = 48
TC2_CUBLAS_WS_BYTES = 32 << 20

# Canonical compute capability -> arch tag mapping.
ARCH_TAGS: dict[tuple[int, int], str] = {
    (8, 0): "sm80",
    (8, 6): "sm86",
    (8, 9): "sm89",
    (9, 0): "sm90a",
    (12, 0): "sm120a",
}

ARCH_IDS: dict[str, int] = {
    "sm80": 80,
    "sm86": 86,
    "sm89": 89,
    "sm90a": 90,
    "sm100a": 100,
    "sm120a": 120,
}

# Status codes matching tc2_trunk_abi.h.
TC2_OK = 0
TC2_ERR_INVALID_ARG = 1
TC2_ERR_UNSUPPORTED_ARCH = 2
TC2_ERR_OOM = 3
TC2_ERR_OVERFLOW = 4
TC2_ERR_CAPTURE_UNSAFE = 5
TC2_ERR_CUDA = 6

# Save group bitmask matching tc2_tape_abi.h.
TC2_SAVE_NONE = 0
TC2_SAVE_Z_BOUNDS = 1 << 0
TC2_SAVE_M_TRACK = 1 << 1
TC2_SAVE_TRIMUL_TRI = 1 << 2
TC2_SAVE_TRIATTN_O_LSE = 1 << 3
TC2_SAVE_PT_1BIT = 1 << 4
TC2_SAVE_LN_STATS = 1 << 5
TC2_SAVE_TM_PROJ_GATE = 1 << 6
TC2_SAVE_TM_PLANES = 1 << 7
TC2_SAVE_TA_QKVG = 1 << 8

# Tape presets matching tc2_tape_abi.h.
TC2_TAPE_TIER_0_NONE = 0
TC2_TAPE_TIER_1_CKPT_ONLY = 1
TC2_TAPE_TIER_2_COMPACT = 2
TC2_TAPE_TIER_3_BALANCED = 3
TC2_TAPE_TIER_4_FULL_SAVE = 4
TC2_TAPE_TIER_AUTO = 5

# Composable zero-wasted-replay save masks matching tc2_tape_planner.hpp.
TC2_SAVE_MASK_T2_LITE = (
    TC2_SAVE_Z_BOUNDS | TC2_SAVE_M_TRACK | TC2_SAVE_PT_1BIT | TC2_SAVE_LN_STATS
)
TC2_SAVE_MASK_T3_TM = (
    TC2_SAVE_MASK_T2_LITE | TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PLANES | TC2_SAVE_TM_PROJ_GATE
)
TC2_SAVE_MASK_T3_TA = (
    TC2_SAVE_MASK_T2_LITE | TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_TA_QKVG
)
TC2_SAVE_MASK_T4_FULL = (
    TC2_SAVE_MASK_T3_TM | TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_TA_QKVG
)

_DIGEST_PATTERNS = ("*.cu", "*.cuh", "*.inc", "*.cpp", "*.hpp", "*.h", "*.ver")
_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_PTXAS_ENTRY_RE = re.compile(r"ptxas\s+info\s*:\s*Compiling entry function\s+'([^']+)'(?:\s+for\s+'([^']+)')?")
_PTXAS_FUNC_PROPS_RE = re.compile(r"ptxas\s+info\s*:\s*Function properties for\s+(\S+)")
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_REGS_RE = re.compile(r"ptxas\s+info\s*:\s*Used\s+(\d+)\s+registers")


# ---------------------------------------------------------------------------
# Process-wide build concurrency & atomic locking
# ---------------------------------------------------------------------------

def _available_ram_gib() -> float:
    """Return available host RAM in GiB respecting Linux cgroup v2/v1 limits."""
    avail_bytes: int | None = None
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_bytes = int(parts[1]) * 1024
                    break
    except Exception:
        pass
    for max_path, cur_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            mp = Path(max_path)
            cp = Path(cur_path)
            if not (mp.is_file() and cp.is_file()):
                continue
            raw_max = mp.read_text(encoding="utf-8").strip()
            if not raw_max or raw_max == "max":
                continue
            lim = int(raw_max)
            if lim <= 0 or lim >= (1 << 50):
                continue
            used = int(cp.read_text(encoding="utf-8").strip())
            if max_path == "/sys/fs/cgroup/memory.max":
                try:
                    stat_p = Path("/sys/fs/cgroup/memory.stat")
                    if stat_p.is_file():
                        for line in stat_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                            if line.startswith("inactive_file "):
                                parts = line.split()
                                if len(parts) >= 2 and parts[1].isdigit():
                                    used = max(0, used - int(parts[1]))
                                break
                except Exception:
                    pass
            cg_avail = max(0, lim - used)
            avail_bytes = cg_avail if avail_bytes is None else min(avail_bytes, cg_avail)
            break
        except Exception:
            continue
    if avail_bytes is None:
        return 0.0
    return avail_bytes / float(1 << 30)


def _auto_nvcc_jobs() -> int:
    cpu_avail = os.cpu_count() or 4
    avail_gib = _available_ram_gib()
    if avail_gib > 0.0:
        return max(2, min(16, cpu_avail, int(avail_gib // 2.5)))
    return max(2, min(16, cpu_avail))


def _nvcc_jobs() -> int:
    from ariax_formers.core import env as _afm_env

    # Delegate to afm_env.nvcc_jobs() for env override and auto-scaling; fall back to
    # the local RAM/cgroup-v2-safe formula when unset and afm_env returns legacy default 4.
    afm_fn = getattr(_afm_env, "nvcc_jobs", None)
    if callable(afm_fn):
        try:
            val = int(afm_fn())
            if _afm_env.get_env_str("AFM_NVCC_JOBS", default=None) is not None or val != 4:
                return max(1, val)
        except Exception:
            pass
    return _auto_nvcc_jobs()


_nvcc_slots = threading.Condition()
_nvcc_active = 0


def _run_bounded(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    global _nvcc_active
    limit = _nvcc_jobs()
    with _nvcc_slots:
        _nvcc_slots.wait_for(lambda: _nvcc_active < limit)
        _nvcc_active += 1
    try:
        return subprocess.run(cmd, capture_output=True, text=True)
    finally:
        with _nvcc_slots:
            _nvcc_active -= 1
            _nvcc_slots.notify_all()


@contextmanager
def _destination_lock(out_path: Path):
    with out_path.with_suffix(out_path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _cache_dir(subdir: str = "cuda_trunk") -> Path:
    from ariax_formers.core import env as _afm_env

    d = Path(_afm_env.cache_root()) / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _obj_cache_dir(arch_tag: str, *, cache_root: Path | None = None) -> Path:
    """Return content-addressed per-TU object cache dir ``<cache_root>/obj/<arch>``."""
    if cache_root is None:
        from ariax_formers.core import env as _afm_env

        base = Path(_afm_env.cache_root())
    else:
        base = Path(cache_root)
    d = base / "obj" / _sanitize_tag(arch_tag)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_bytes_cached(path: Path, file_cache: dict[Path, bytes] | None) -> bytes:
    if file_cache is not None and path in file_cache:
        return file_cache[path]
    data = path.read_bytes()
    if file_cache is not None:
        file_cache[path] = data
    return data


def _resolve_local_include(inc_name: str, current_file: Path, include_dirs: Sequence[Path]) -> Path | None:
    cand = current_file.parent / inc_name
    if cand.is_file():
        return cand.resolve()
    for inc_dir in include_dirs:
        cand = Path(inc_dir) / inc_name
        if cand.is_file():
            return cand.resolve()
    return None


def collect_transitive_local_includes(
    src_path: Path,
    include_dirs: Sequence[Path] = (),
    *,
    file_cache: dict[Path, bytes] | None = None,
    dep_cache: dict[Path, list[Path]] | None = None,
) -> list[Path]:
    """Return sorted resolved local ``#include "..."`` dependencies (transitive, cycle-safe)."""
    root = Path(src_path).resolve()
    if dep_cache is not None and root in dep_cache:
        return dep_cache[root]

    norm_dirs = tuple(Path(d).resolve() for d in include_dirs if d)
    seen: set[Path] = {root}
    deps: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        raw = _read_bytes_cached(cur, file_cache)
        text = raw.decode("utf-8", errors="ignore")
        for inc_name in _LOCAL_INCLUDE_RE.findall(text):
            resolved = _resolve_local_include(inc_name, cur, norm_dirs)
            if resolved is not None and resolved not in seen:
                seen.add(resolved)
                deps.append(resolved)
                stack.append(resolved)
    deps.sort(key=lambda p: str(p))
    if dep_cache is not None:
        dep_cache[root] = deps
    return deps


def tu_object_hash(
    src_path: Path,
    *,
    arch_tag: str,
    compile_flags: Sequence[str],
    compiler_tag: str = "",
    include_dirs: Sequence[Path] = (),
    file_cache: dict[Path, bytes] | None = None,
    dep_cache: dict[Path, list[Path]] | None = None,
) -> str:
    """SHA-256[:16] over a TU, its transitive local ``#include "..."`` headers, flags, and arch."""
    resolved_src = Path(src_path).resolve()
    h = hashlib.sha256()
    h.update(b"obj-cache-v1\x00")
    h.update(str(arch_tag).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(compiler_tag).encode("utf-8"))
    h.update(b"\x00")
    h.update(" ".join(str(x) for x in compile_flags).encode("utf-8"))
    h.update(b"\x00")
    h.update(resolved_src.name.encode("utf-8"))
    h.update(b"\x00")
    h.update(_read_bytes_cached(resolved_src, file_cache))
    h.update(b"\x00")
    deps = collect_transitive_local_includes(
        resolved_src, include_dirs, file_cache=file_cache, dep_cache=dep_cache
    )
    for dep in deps:
        h.update(str(dep).encode("utf-8"))
        h.update(b"\x00")
        h.update(_read_bytes_cached(dep, file_cache))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def tu_matches_focus(src_path: Path, focus_tu: str | None) -> bool:
    """Return True if *src_path* matches any comma-separated substring in *focus_tu*."""
    if not focus_tu:
        return False
    tokens = [tok.strip() for tok in str(focus_tu).split(",") if tok.strip()]
    if not tokens:
        return False
    hay = str(src_path).replace("\\", "/")
    name = Path(src_path).name
    return any(tok in hay or tok in name for tok in tokens)


def select_focus_tus(sources: Sequence[Path], focus_tu: str | None) -> list[Path]:
    """Return matching TUs for *focus_tu*, raising ValueError if a non-empty filter matches none."""
    if not focus_tu or not str(focus_tu).strip():
        return list(sources)
    matched = [p for p in sources if tu_matches_focus(p, focus_tu)]
    if not matched:
        raise ValueError(f"focus_tu={focus_tu!r} matched no translation units")
    return matched


def should_compile_tu(
    src_path: Path,
    obj_path: Path,
    *,
    focus_tu: str | None = None,
    clean: bool = False,
    force: bool = False,
) -> bool:
    """Decide whether *src_path* needs compilation into *obj_path*."""
    if clean:
        return True
    if not obj_path.is_file() or obj_path.stat().st_size == 0:
        return True
    if focus_tu and str(focus_tu).strip():
        return tu_matches_focus(src_path, focus_tu)
    return bool(force)


def device_tu_extra_flags(src_path: Path | str, arch_tag: str) -> tuple[str, ...]:
    """Return mandatory per-TU nvcc compile flags keyed by source filename and arch."""
    name = Path(src_path).name
    if name == "ecosystem_ext_tu.cu":
        return ("-DAFM_ECO_HAS_CUDA=1",)
    if name == "pf_wide_diff_sm90a_tu.cu" and arch_tag == "sm90a":
        return ("-maxrregcount=168",)
    return ()


def plan_core_object_cache(
    host_cpps: Sequence[Path],
    cu_files: Sequence[Path],
    *,
    arch_tag: str,
    host_flags: Sequence[str],
    device_flags: Sequence[str],
    host_compiler_tag: str = "",
    device_compiler_tag: str = "",
    include_dirs: Sequence[Path] = (),
    cache_root: Path | None = None,
    focus_tu: str | None = None,
    clean: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Build per-TU object cache plan with content hashes and compile/reuse decisions."""
    all_srcs = [*host_cpps, *cu_files]
    eff_focus = focus_tu.strip() if isinstance(focus_tu, str) and focus_tu.strip() else None
    if eff_focus is not None:
        select_focus_tus(all_srcs, eff_focus)
    obj_dir = _obj_cache_dir(arch_tag, cache_root=cache_root)
    file_cache: dict[Path, bytes] = {}
    dep_cache: dict[Path, list[Path]] = {}
    plan: list[dict[str, Any]] = []
    for kind, src_list, flags, ctag in (
        ("host", host_cpps, host_flags, host_compiler_tag),
        ("device", cu_files, device_flags, device_compiler_tag),
    ):
        prefix = "host" if kind == "host" else "dev"
        for src in src_list:
            extra_flags = device_tu_extra_flags(src, arch_tag) if kind == "device" else ()
            eff_flags = (*flags, *extra_flags) if extra_flags else flags
            h = tu_object_hash(
                src,
                arch_tag=arch_tag,
                compile_flags=eff_flags,
                compiler_tag=ctag,
                include_dirs=include_dirs,
                file_cache=file_cache,
                dep_cache=dep_cache,
            )
            stem = _sanitize_tag(Path(src).stem)
            obj_path = obj_dir / f"{prefix}_{stem}_{h}.o"
            compile_now = should_compile_tu(
                src, obj_path, focus_tu=eff_focus, clean=clean, force=force
            )
            plan.append(
                {
                    "kind": kind,
                    "src": Path(src),
                    "hash": h,
                    "obj_path": obj_path,
                    "compile": compile_now,
                    "extra_flags": extra_flags,
                }
            )
    return plan


def parse_ptxas_spill_report(stderr: str) -> list[dict[str, Any]]:
    """Parse ``nvcc --ptxas-options=-v`` output into per-kernel register/spill records."""
    records: list[dict[str, Any]] = []
    by_kernel: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    pending_arch: str | None = None

    def _get_or_create(kernel: str, arch: str | None = None) -> dict[str, Any]:
        rec = by_kernel.get(kernel)
        if rec is None:
            rec = {
                "kernel": kernel,
                "arch": arch,
                "registers": None,
                "stack_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
            }
            by_kernel[kernel] = rec
            records.append(rec)
        elif arch and not rec.get("arch"):
            rec["arch"] = arch
        return rec

    for line in str(stderr or "").splitlines():
        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry:
            pending_arch = m_entry.group(2)
            current = _get_or_create(m_entry.group(1), pending_arch)
            continue
        m_fp = _PTXAS_FUNC_PROPS_RE.search(line)
        if m_fp:
            current = _get_or_create(m_fp.group(1), pending_arch)
            continue
        m_spill = _PTXAS_SPILL_RE.search(line)
        if m_spill and current is not None:
            current["stack_bytes"] = int(m_spill.group(1))
            current["spill_stores_bytes"] = int(m_spill.group(2))
            current["spill_loads_bytes"] = int(m_spill.group(3))
            continue
        m_regs = _PTXAS_REGS_RE.search(line)
        if m_regs and current is not None:
            current["registers"] = int(m_regs.group(1))
    return records


def check_ptxas_zero_spill(
    stderr: str,
    *,
    allow_stack: bool = True,
) -> tuple[bool, list[dict[str, Any]]]:
    """Verify 0 B register spill stores/loads from ``--ptxas-options=-v`` stderr."""
    records = parse_ptxas_spill_report(stderr)
    offenders: list[dict[str, Any]] = []
    for rec in records:
        if rec["spill_stores_bytes"] > 0 or rec["spill_loads_bytes"] > 0:
            offenders.append(rec)
        elif not allow_stack and rec["stack_bytes"] > 0:
            offenders.append(rec)
    return len(offenders) == 0, offenders


def _find_host_cxx() -> str:
    env_cxx = os.environ.get("CXX", "").strip()
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    # Prefer g++ on Linux for native -fno-gnu-unique support; clang++ on macOS.
    cands = ("g++", "clang++", "c++") if sys.platform.startswith("linux") else ("clang++", "g++", "c++")
    for cand in cands:
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No C++20 host compiler (g++/clang++) found on PATH.")


_FLAG_PROBE_CACHE: dict[tuple[str, str], bool] = {}


def compiler_supports_flag(compiler: str, flag: str) -> bool:
    """Feature-probe whether ``compiler`` accepts ``flag`` without error."""
    key = (compiler, flag)
    if key in _FLAG_PROBE_CACHE:
        return _FLAG_PROBE_CACHE[key]
    try:
        proc = subprocess.run(
            [compiler, "-Werror", flag, "-x", "c++", "-fsyntax-only", "-"],
            input="int tc2_flag_probe(void) { return 0; }\n",
            capture_output=True,
            text=True,
            check=False,
        )
        ok = proc.returncode == 0
    except OSError:
        ok = False
    _FLAG_PROBE_CACHE[key] = ok
    return ok


def _find_nvcc() -> str | None:
    env_nvcc = os.environ.get("NVCC", "").strip()
    if env_nvcc and os.path.isfile(env_nvcc):
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13/bin/nvcc", "/usr/local/cuda-12/bin/nvcc"):
        if os.path.isfile(cand):
            return cand
    try:
        import nvidia  # type: ignore[import-not-found]
        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("**/bin/nvcc")):
                if p.is_file():
                    return str(p)
    except Exception:
        pass
    return None


def _nvcc_toolkit_root(nvcc: str | None) -> Path | None:
    if not nvcc:
        return None
    try:
        root = Path(nvcc).resolve().parent.parent
    except OSError:
        return None
    return root if root.is_dir() else None


_NVCC_MAJOR_CACHE: dict[str, int | None] = {}


def _detect_nvcc_cuda_major(nvcc: str | None) -> int | None:
    if not nvcc:
        return None
    if nvcc in _NVCC_MAJOR_CACHE:
        return _NVCC_MAJOR_CACHE[nvcc]
    major: int | None = None
    try:
        proc = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
        m = re.search(r"release\s+(\d+)\.\d+", (proc.stdout or "") + "\n" + (proc.stderr or ""))
        if m:
            major = int(m.group(1))
    except Exception:
        major = None
    _NVCC_MAJOR_CACHE[nvcc] = major
    return major


def _cuda_major_from_header_dir(inc_dir: Path) -> int | None:
    for hdr, pat in (
        ("cuda.h", r"#define\s+CUDA_VERSION\s+(\d+)"),
        ("cuda_runtime_api.h", r"#define\s+CUDART_VERSION\s+(\d+)"),
    ):
        hp = inc_dir / hdr
        if hp.is_file():
            try:
                txt = hp.read_text(encoding="utf-8", errors="ignore")[:65536]
                m = re.search(pat, txt)
                if m:
                    return int(m.group(1)) // 1000
            except OSError:
                pass
    return None


def _cuda_include_major(inc_dir: Path | str, *, is_nvidia_pkg: bool = False) -> int | None:
    p = Path(inc_dir)
    maj = _cuda_major_from_header_dir(p)
    if maj is not None:
        return maj
    for seg in p.parts:
        low = seg.lower()
        m = re.fullmatch(r"cuda-(\d+)(?:\.\d+)?", low) or re.fullmatch(r"cu(\d+)", low)
        if m:
            return int(m.group(1))
    if is_nvidia_pkg and p.name == "include":
        pkg_dir = p.parent
        nv_root = pkg_dir.parent
        for sib_name in ("cuda_runtime", "cuda_cudart", "cu13", "cu12"):
            sib_inc = nv_root / sib_name / "include"
            if sib_inc.is_dir():
                sib_maj = _cuda_major_from_header_dir(sib_inc)
                if sib_maj is not None:
                    return sib_maj
        site_dir = nv_root.parent
        if site_dir.is_dir():
            norm_pkg = pkg_dir.name.replace("-", "_").lower()
            for pat in (f"nvidia_{norm_pkg}_cu*.dist-info", "nvidia_cuda_runtime_cu*.dist-info"):
                for di in sorted(site_dir.glob(pat)):
                    m = re.search(r"_cu(\d+)-", di.name.lower())
                    if m:
                        return int(m.group(1))
    return None


_REQUIRED_CUDA_HEADERS = ("cuda_runtime.h", "cublas_v2.h", "crt/host_defines.h")


def _has_required_cuda_headers(inc_dirs: Sequence[str]) -> bool:
    return all(any((Path(d) / rel).is_file() for d in inc_dirs) for rel in _REQUIRED_CUDA_HEADERS)


def _cuda_include_dirs(*, nvcc: str | None = None) -> list[str]:
    dirs: list[str] = []

    def _add_dir(p: Path, *, check_major: int | None = None, is_nvidia_pkg: bool = False) -> bool:
        if not p.is_dir():
            return False
        sp = str(p)
        if sp in dirs:
            return False
        if check_major is not None:
            cand_maj = _cuda_include_major(p, is_nvidia_pkg=is_nvidia_pkg)
            if cand_maj is not None and cand_maj != check_major:
                return False
        dirs.append(sp)
        return True

    toolkit = _nvcc_toolkit_root(nvcc)
    nvcc_major = _detect_nvcc_cuda_major(nvcc)
    if nvcc_major is None and toolkit is not None:
        nvcc_major = _cuda_include_major(toolkit / "include")
    tk_has_crt_or_rt = False
    if toolkit is not None:
        tk_cands = [toolkit / "include", *sorted(toolkit.glob("targets/*/include"))]
        for tk_inc in tk_cands:
            if _add_dir(tk_inc):
                if (
                    (tk_inc / "cuda_runtime.h").is_file()
                    or (tk_inc / "crt" / "host_config.h").is_file()
                    or (tk_inc / "crt" / "host_defines.h").is_file()
                ):
                    tk_has_crt_or_rt = True
        if _has_required_cuda_headers(dirs):
            return dirs
    seen_prefixes: set[str] = set()
    for raw_prefix in (sys.prefix, os.environ.get("CONDA_PREFIX", "")):
        if not raw_prefix:
            continue
        pref = Path(raw_prefix)
        pref_key = str(pref)
        if pref_key in seen_prefixes or not pref.is_dir():
            continue
        seen_prefixes.add(pref_key)
        for p_inc in (pref / "include", *sorted(pref.glob("targets/*/include"))):
            if _add_dir(p_inc, check_major=nvcc_major):
                if (
                    (p_inc / "cuda_runtime.h").is_file()
                    or (p_inc / "crt" / "host_config.h").is_file()
                    or (p_inc / "crt" / "host_defines.h").is_file()
                ):
                    tk_has_crt_or_rt = True
        if _has_required_cuda_headers(dirs):
            return dirs
    for cand in ("/usr/local/cuda/include", "/usr/local/cuda-13/include", "/usr/local/cuda-12/include"):
        _add_dir(Path(cand), check_major=nvcc_major)
    if _has_required_cuda_headers(dirs):
        return dirs
    try:
        import nvidia  # type: ignore[import-not-found]
        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("*/include")):
                if p.parent.name == "cuda_nvcc" and tk_has_crt_or_rt:
                    continue
                _add_dir(p, check_major=nvcc_major, is_nvidia_pkg=True)
    except Exception:
        pass
    return dirs


def _cuda_runtime_link_args(*, nvcc: str | None = None) -> list[str]:
    """Return shared ``libcudart`` link flags, supporting pip-only versioned SONAMEs.

    Prefers ``-cudart shared`` when an unversioned ``libcudart.so`` exists, and
    falls back to ``-cudart none ... -l:libcudart.so.{13,12}`` (placed after
    object files by ``core_cuda_link_command``) when only the versioned SONAME
    wheel library is present (e.g. ``nvidia/cu13/lib/libcudart.so.13``).
    """
    candidates: list[Path] = []
    toolkit = _nvcc_toolkit_root(nvcc)
    if toolkit is not None:
        for sub in ("lib64", "lib"):
            cand = toolkit / sub
            if cand.is_dir():
                candidates.append(cand)
    for raw in ("/usr/local/cuda/lib64", "/usr/local/cuda-13/lib64", "/usr/local/cuda-12/lib64"):
        p = Path(raw)
        if p.is_dir() and p not in candidates:
            candidates.append(p)
    try:
        import nvidia  # type: ignore[import-not-found]
        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("*/lib")):
                if p.is_dir() and p not in candidates:
                    candidates.append(p)
    except Exception:
        pass
    for d in candidates:
        if (d / "libcudart.so").is_file():
            return ["-cudart", "shared"]
    for d in candidates:
        for soname in ("libcudart.so.13", "libcudart.so.12"):
            if (d / soname).is_file():
                sp = str(d)
                return ["-cudart", "none", "-L", sp, "-Xlinker", f"-rpath,{sp}", f"-l:{soname}"]
    return []


def _cuda_lib_link_args(*, with_lt: bool = False, nvcc: str | None = None) -> list[str]:
    """Find libcublas / libcublasLt link dirs and flags preferring versioned SONAMEs."""
    lib_dirs: list[str] = []
    cublas_soname: str | None = None
    cublaslt_soname: str | None = None
    toolkit = _nvcc_toolkit_root(nvcc)
    if toolkit is not None:
        for sub in ("lib64", "lib"):
            cand = toolkit / sub
            if not cand.is_dir():
                continue
            sp = str(cand)
            found_cb = False
            for soname in ("libcublas.so.13", "libcublas.so.12", "libcublas.so"):
                if (cand / soname).is_file():
                    if cublas_soname is None:
                        cublas_soname = soname
                    found_cb = True
                    break
            for soname in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
                if (cand / soname).is_file() and cublaslt_soname is None:
                    cublaslt_soname = soname
            if found_cb and (not with_lt or cublaslt_soname is not None):
                args = ["-L", sp, "-Xlinker", f"-rpath,{sp}"]
                args.append("-lcublas" if cublas_soname == "libcublas.so" else f"-l:{cublas_soname}")
                if with_lt:
                    args.append("-lcublasLt" if cublaslt_soname in (None, "libcublasLt.so") else f"-l:{cublaslt_soname}")
                return args
    for cand in ("/usr/local/cuda/lib64", "/usr/local/cuda-13/lib64", "/usr/local/cuda-12/lib64"):
        if os.path.isdir(cand):
            lib_dirs.append(cand)
            for soname in ("libcublas.so.13", "libcublas.so.12", "libcublas.so"):
                if (Path(cand) / soname).is_file() and cublas_soname is None:
                    cublas_soname = soname
                    break
            for soname in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
                if (Path(cand) / soname).is_file() and cublaslt_soname is None:
                    cublaslt_soname = soname
                    break
    try:
        import nvidia  # type: ignore[import-not-found]
        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("*/lib")):
                if not p.is_dir():
                    continue
                sp = str(p)
                if sp not in lib_dirs:
                    lib_dirs.append(sp)
                for soname in ("libcublas.so.13", "libcublas.so.12", "libcublas.so"):
                    if (p / soname).is_file() and cublas_soname is None:
                        cublas_soname = soname
                        break
                for soname in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
                    if (p / soname).is_file() and cublaslt_soname is None:
                        cublaslt_soname = soname
                        break
    except Exception:
        pass
    args: list[str] = []
    for d in lib_dirs:
        args.extend(["-L", d])
    args.append("-lcublas" if cublas_soname in (None, "libcublas.so") else f"-l:{cublas_soname}")
    if with_lt:
        args.append("-lcublasLt" if cublaslt_soname in (None, "libcublasLt.so") else f"-l:{cublaslt_soname}")
    return args


def _compiler_abi_tag(compiler: str) -> str:
    """Return full normalized ``--version`` output (not only the first line)."""
    try:
        out = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False)
        text = ((out.stdout or "") + "\n" + (out.stderr or "")).strip()
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
        return "\n".join(lines) if lines else Path(compiler).name
    except Exception:
        return Path(compiler).name


def _jax_version_tag() -> str:
    try:
        import jax
        return str(jax.__version__)
    except Exception:
        return "nojax"


def _jax_version_tag_loaded() -> str:
    """Return loaded ``jax.__version__`` without importing ``jax``."""
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return "nojax"
    try:
        ver = getattr(jax_mod, "__version__", None)
    except Exception:
        ver = None
    return str(ver) if ver else "nojax"


def _read_xla_ffi_api_tag(jax_ffi_mod: Any) -> str | None:
    try:
        inc_fn = getattr(jax_ffi_mod, "include_dir", None)
        if not callable(inc_fn):
            return None
        c_api = Path(inc_fn()) / "xla" / "ffi" / "api" / "c_api.h"
        if not c_api.is_file():
            return None
        txt = c_api.read_text(encoding="utf-8", errors="ignore")
        maj = min_ = ""
        for line in txt.splitlines():
            if "XLA_FFI_API_MAJOR" in line and line.strip().startswith("#define"):
                maj = line.split()[-1]
            elif "XLA_FFI_API_MINOR" in line and line.strip().startswith("#define"):
                min_ = line.split()[-1]
        return f"ffi_api:{maj}.{min_}"
    except Exception:
        return None


def _jaxlib_abi_tag() -> str:
    """Return jaxlib version + XLA FFI API major/minor constants."""
    parts = [f"jax:{_jax_version_tag()}"]
    try:
        import jaxlib
        parts.append(f"jaxlib:{jaxlib.__version__}")
    except Exception:
        parts.append("jaxlib:missing")
    try:
        import jax.ffi
        ffi_tag = _read_xla_ffi_api_tag(jax.ffi)
        if ffi_tag is not None:
            parts.append(ffi_tag)
    except Exception:
        pass
    return "|".join(parts)


def _jaxlib_abi_tag_loaded() -> str:
    """Return jaxlib/FFI ABI tag from already-loaded ``sys.modules`` without importing."""
    parts = [f"jax:{_jax_version_tag_loaded()}"]
    jaxlib_mod = sys.modules.get("jaxlib")
    try:
        jaxlib_ver = getattr(jaxlib_mod, "__version__", None) if jaxlib_mod is not None else None
    except Exception:
        jaxlib_ver = None
    parts.append(f"jaxlib:{jaxlib_ver}" if jaxlib_ver else "jaxlib:missing")
    jax_ffi_mod = sys.modules.get("jax.ffi")
    if jax_ffi_mod is not None:
        try:
            ffi_tag = _read_xla_ffi_api_tag(jax_ffi_mod)
        except Exception:
            ffi_tag = None
        if ffi_tag is not None:
            parts.append(ffi_tag)
    return "|".join(parts)


def ffi_include_flags() -> list[str]:
    """Use ``-isystem`` for JAX FFI headers so ``-Wall -Wextra -Werror`` never fails on jaxlib."""
    import jax.ffi
    return ["-isystem", str(jax.ffi.include_dir())]


# ---------------------------------------------------------------------------
# Architecture flags & full-tree source digest
# ---------------------------------------------------------------------------

def arch_flags(cc: tuple[int, int]) -> tuple[str, list[str]]:
    """Return (arch_tag, nvcc_flags) for Ampere, Ada, Hopper, or Blackwell."""
    if cc == (9, 0):
        return "sm90a", [
            "-gencode=arch=compute_90a,code=sm_90a",
            "-DTC2_SM90_NO_TORCH=1",
            "-DTC2_ARCH_ID=90",
            "-DTC2_SM90A_K1K3B_TEST_API=1",
            "-DTC2_SM90A_ONCHIP_TEST_API=1",
        ]
    if cc == (12, 0):
        return "sm120a", [
            "-gencode=arch=compute_120a,code=sm_120a",
            "-DTC2_SM120=1", "-DMWE_SM120=1", "-DTRIATTN_SM120=1", "-DTC2_ARCH_ID=120",
        ]
    if cc == (8, 9):
        return "sm89", [
            "-gencode=arch=compute_89,code=sm_89",
            "-DMWE_SM120=1", "-DTRIATTN_SM120=1", "-DMWE_SM86=1", "-DTC2_ARCH_ID=89",
        ]
    if cc == (8, 6):
        return "sm86", [
            "-gencode=arch=compute_86,code=sm_86",
            "-DMWE_SM120=1", "-DTRIATTN_SM120=1", "-DMWE_SM86=1", "-DTC2_ARCH_ID=86",
        ]
    if cc == (8, 0):
        return "sm80", ["-gencode=arch=compute_80,code=sm_80", "-DTC2_ARCH_ID=80"]
    if cc == (10, 0):
        raise RuntimeError(
            "SM100a (Blackwell datacenter) is not yet supported in the native CUDA trunk; "
            "awaiting dedicated SM100/tcgen05 kernels and dispatch tables."
        )
    raise RuntimeError(f"Unsupported CUDA compute capability for native CUDA trunk: {cc}")


def host_compile_flags(
    *,
    is_linux_elf: bool,
    is_shared: bool = True,
    compiler: str | None = None,
    use_no_gnu_unique: bool | None = None,
) -> list[str]:
    """Strict C++20 hidden-visibility host compilation flags."""
    flags = [
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    if is_linux_elf:
        if use_no_gnu_unique is None:
            want_no_gnu_unique = True if compiler is None else compiler_supports_flag(compiler, "-fno-gnu-unique")
        else:
            want_no_gnu_unique = bool(use_no_gnu_unique)
        if want_no_gnu_unique:
            flags.append("-fno-gnu-unique")
    if is_shared:
        flags.append("-shared" if is_linux_elf else "-dynamiclib")
    return flags


def cuda_link_command(
    nvcc: str,
    arch_nvcc_flags: list[str],
    objs: list[str],
    out_so: Path,
    *,
    host_cxx: str | None = None,
    is_linux_elf: bool = True,
    version_script: Path | None = None,
    with_lt: bool = False,
    cuda_lib_args: list[str] | None = None,
) -> list[str]:
    """Link mixed C++20 host + C++17 device objects through ``nvcc -shared`` + cuBLAS/cuBLASLt."""
    if version_script is None and is_linux_elf:
        version_script = _csrc_paths()["version_script"]
    lib_args = _cuda_lib_link_args(with_lt=with_lt) if cuda_lib_args is None else list(cuda_lib_args)
    cmd = [nvcc, "-shared"]
    if host_cxx:
        cmd.extend(["-ccbin", str(host_cxx)])
    cmd.extend([*arch_nvcc_flags, *objs, *lib_args])
    if is_linux_elf:
        cmd.extend(["-Xlinker", "--exclude-libs,ALL", "-Xlinker", f"--version-script={version_script}"])
    cmd.extend(["-o", str(out_so)])
    return cmd


def source_digest(
    root: Path | None = None,
    *,
    arch_tag: str = "cpu",
    host_cxx_tag: str = "",
    cuda_tag: str = "",
    jax_tag: str | None = None,
    jaxlib_tag: str | None = None,
    compile_flags: tuple[str, ...] | list[str] = (),
    link_flags: tuple[str, ...] | list[str] = (),
    extra_files: tuple[Path, ...] = (),
) -> str:
    """SHA-256[:16] over all .cu/.cuh/.inc/.cpp/.hpp/.h/.ver files + full ABI/compiler/flag tags."""
    if root is None:
        root = _csrc_paths()["dir"]
    h = hashlib.sha256()
    seen: set[Path] = set()
    files: list[Path] = []
    for pat in _DIGEST_PATTERNS:
        for p in sorted(root.rglob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    for p in extra_files:
        if p.is_file() and p not in seen:
            seen.add(p)
            files.append(p)
    files.sort(key=lambda p: str(p))
    for p in files:
        try:
            rel = str(p.relative_to(root))
        except ValueError:
            rel = p.name
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    jtag = _jax_version_tag() if jax_tag is None else jax_tag
    jltag = _jaxlib_abi_tag() if jaxlib_tag is None else jaxlib_tag
    norm_c = " ".join(str(x) for x in compile_flags)
    norm_l = " ".join(str(x) for x in link_flags)
    h.update(
        (
            f"abi:v{TC2_TRUNK_ABI_VERSION}|arch:{arch_tag}|cxx:{host_cxx_tag}"
            f"|cuda:{cuda_tag}|jax:{jtag}|jaxlib:{jltag}"
            f"|cflags:{norm_c}|lflags:{norm_l}"
        ).encode("utf-8")
    )
    h.update(b"|iso:hidden,no-gnu-unique-probed,exclude-libs-ALL,ver-script,nvcc-link")
    return h.hexdigest()[:16]


def core_cuda_link_command(
    nvcc: str,
    arch_nvcc_flags: list[str],
    objs: list[str],
    out_so: Path,
    *,
    soname: str | None = None,
    host_cxx: str | None = None,
    is_linux_elf: bool = True,
    version_script: Path | None = None,
    cudart_args: list[str] | None = None,
    cuda_lib_args: list[str] | None = None,
) -> list[str]:
    """Link ``libariax_formers_core_{arch}_{core_digest}.so`` via ``nvcc -shared`` (no LT, no -lcuda)."""
    if version_script is None and is_linux_elf:
        version_script = _csrc_paths()["version_script"]
    rt_args = _cuda_runtime_link_args(nvcc=nvcc) if cudart_args is None else list(cudart_args)
    rt_pre: list[str] = []
    rt_post: list[str] = []
    if len(rt_args) >= 2 and rt_args[0] == "-cudart":
        rt_pre = rt_args[:2]
        rt_post = rt_args[2:]
    else:
        rt_post = rt_args
    lib_args = _cuda_lib_link_args(with_lt=False, nvcc=nvcc) if cuda_lib_args is None else list(cuda_lib_args)
    cmd = [nvcc, "-shared"]
    if host_cxx:
        cmd.extend(["-ccbin", str(host_cxx)])
    cmd.extend([*arch_nvcc_flags, *rt_pre, *objs, *lib_args, *rt_post])
    if is_linux_elf:
        if soname:
            cmd.extend(["-Xlinker", f"-soname,{soname}"])
        cmd.extend(["-Xlinker", "--exclude-libs,ALL", "-Xlinker", f"--version-script={version_script}"])
    cmd.extend(["-o", str(out_so)])
    return cmd


def jax_ffi_link_command(
    cxx: str,
    objs: list[str],
    core_so_path: Path,
    out_so: Path,
    *,
    is_linux_elf: bool = True,
    version_script: Path | None = None,
) -> list[str]:
    """Link thin host-only ``libariax_formers_jax_ffi_*.so`` against ``core.so`` via ``$ORIGIN``."""
    if version_script is None and is_linux_elf:
        version_script = _csrc_paths()["ffi_version_script"]
    cmd = [cxx, "-shared" if is_linux_elf else "-dynamiclib", *objs]
    cmd.extend([f"-L{core_so_path.parent}"])
    if is_linux_elf:
        cmd.extend([
            f"-l:{core_so_path.name}",
            "-Wl,-rpath,$ORIGIN",
            "-Wl,--exclude-libs,ALL",
            f"-Wl,--version-script={version_script}",
        ])
    else:
        cmd.extend([str(core_so_path), "-Wl,-rpath,@loader_path"])
    cmd.extend(["-o", str(out_so)])
    return cmd


def _normalize_flags_for_digest(flags: Sequence[str]) -> list[str]:
    """Strip machine/venv-specific absolute paths so identical builds share one core .so."""
    out: list[str] = []
    items = [str(x) for x in flags]
    i = 0
    n = len(items)
    while i < n:
        tok = items[i]
        if tok in ("-I", "-isystem", "-L") and i + 1 < n and os.path.isabs(items[i + 1]):
            i += 2
            continue
        if tok.startswith("-I") and len(tok) > 2 and os.path.isabs(tok[2:]):
            i += 1
            continue
        if tok.startswith("-isystem") and len(tok) > 8 and os.path.isabs(tok[8:]):
            i += 1
            continue
        if tok.startswith("-L") and len(tok) > 2 and os.path.isabs(tok[2:]):
            i += 1
            continue
        if tok.startswith("-Wl,-rpath,") and os.path.isabs(tok[len("-Wl,-rpath,"):]):
            i += 1
            continue
        if tok.startswith("-Wl,-rpath=") and os.path.isabs(tok[len("-Wl,-rpath="):]):
            i += 1
            continue
        if tok.startswith("-Wl,--version-script="):
            vp = tok[len("-Wl,--version-script="):]
            out.append(f"-Wl,--version-script={Path(vp).name}" if os.path.isabs(vp) else tok)
            i += 1
            continue
        if tok == "-Xlinker" and i + 1 < n:
            nxt = items[i + 1]
            if nxt.startswith("-rpath,") and os.path.isabs(nxt[len("-rpath,"):]):
                i += 2
                continue
            if nxt.startswith("-rpath=") and os.path.isabs(nxt[len("-rpath="):]):
                i += 2
                continue
            if nxt == "-rpath" and i + 3 < n and items[i + 2] == "-Xlinker" and os.path.isabs(items[i + 3]):
                i += 4
                continue
            if nxt.startswith("--version-script="):
                vp = nxt[len("--version-script="):]
                out.append("-Xlinker")
                out.append(f"--version-script={Path(vp).name}" if os.path.isabs(vp) else nxt)
                i += 2
                continue
        if tok == "-ccbin" and i + 1 < n and os.path.isabs(items[i + 1]):
            out.append("-ccbin")
            out.append(Path(items[i + 1]).name)
            i += 2
            continue
        if i == 0 and os.path.isabs(tok):
            out.append(Path(tok).name)
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def core_source_only_digest(
    root: Path | None = None,
    *,
    arch_tag: str,
) -> str:
    """Pure-Python SHA-256[:16] over ``csrc/core/**`` and arch/ABI tags (zero nvcc/cxx)."""
    if root is None:
        root = _csrc_paths()["dir"]
    h = hashlib.sha256()
    seen: set[Path] = set()
    files: list[Path] = []
    for pat in _DIGEST_PATTERNS:
        for p in sorted(root.rglob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    files.sort(key=lambda p: str(p.relative_to(root)))
    for p in files:
        rel = str(p.relative_to(root))
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    h.update(f"core_source_only:v{TC2_TRUNK_ABI_VERSION}|arch:{arch_tag}".encode("utf-8"))
    return h.hexdigest()[:16]


def core_manifest_path(so_path: Path) -> Path:
    """Return sidecar manifest path for a compiled core shared library."""
    return so_path.with_suffix(".manifest.json")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(data)
    try:
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_core_manifest(
    so_path: Path,
    *,
    arch_tag: str,
    full_digest: str,
    source_only_digest: str | None = None,
    abi_version: int = TC2_TRUNK_ABI_VERSION,
) -> Path:
    """Write validated sidecar ``.manifest.json`` alongside ``libariax_formers_core_*.so``."""
    src_digest = (
        core_source_only_digest(arch_tag=arch_tag)
        if source_only_digest is None
        else source_only_digest
    )
    mpath = core_manifest_path(so_path)
    _write_json_atomic(
        mpath,
        {
            "kind": "core",
            "source_only_digest": src_digest,
            "full_digest": full_digest,
            "arch": arch_tag,
            "abi_version": int(abi_version),
            "so_filename": so_path.name,
        },
    )
    return mpath


def core_source_digest(
    root: Path | None = None,
    *,
    arch_tag: str = "cpu",
    host_cxx_tag: str = "",
    cuda_tag: str = "",
    compile_flags: tuple[str, ...] | list[str] = (),
    link_flags: tuple[str, ...] | list[str] = (),
) -> str:
    """SHA-256[:16] over ``csrc/core/**`` (incl. ``sm120a/*.cuh``) + portable build tags.

    Intentionally independent of JAX/jaxlib version, ``csrc/jax_ffi/``, and
    machine/venv-specific absolute ``-I``/``-L``/``-rpath`` paths.
    """
    if root is None:
        root = _csrc_paths()["dir"]
    h = hashlib.sha256()
    seen: set[Path] = set()
    files: list[Path] = []
    for pat in _DIGEST_PATTERNS:
        for p in sorted(root.rglob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    files.sort(key=lambda p: str(p.relative_to(root)))
    for p in files:
        rel = str(p.relative_to(root))
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    # Normalize each segment around "--" independently so argv[0] paths in device flags strip cleanly.
    c_items = [str(x) for x in compile_flags]
    if "--" in c_items:
        sep = c_items.index("--")
        norm_c_list = [
            *_normalize_flags_for_digest(c_items[:sep]),
            "--",
            *_normalize_flags_for_digest(c_items[sep + 1 :]),
        ]
    else:
        norm_c_list = _normalize_flags_for_digest(c_items)
    norm_c = " ".join(norm_c_list)
    norm_l = " ".join(_normalize_flags_for_digest(link_flags))
    h.update(
        (
            f"core_abi:v{TC2_TRUNK_ABI_VERSION}|arch:{arch_tag}|cxx:{host_cxx_tag}"
            f"|cuda:{cuda_tag}|cflags:{norm_c}|lflags:{norm_l}"
        ).encode("utf-8")
    )
    h.update(b"|iso:core-dso-v1,hidden,exclude-libs-ALL,ver-script,nvcc-link")
    return h.hexdigest()[:16]


def jax_ffi_source_digest(
    *,
    ffi_dir: Path | None = None,
    abi_dir: Path | None = None,
    core_digest: str,
    arch_tag: str,
    host_cxx_tag: str = "",
    jax_tag: str | None = None,
    jaxlib_tag: str | None = None,
    compile_flags: tuple[str, ...] | list[str] = (),
    link_flags: tuple[str, ...] | list[str] = (),
) -> str:
    """SHA-256[:16] over ``csrc/jax_ffi/*.{cpp,hpp,h,ver}``, ``csrc/core/abi/*.h``, and JAX tags."""
    csrc_root_dir = _afm_find_csrc_root()
    if ffi_dir is None or abi_dir is None:
        paths = _csrc_paths()
        csrc_root_dir = paths["csrc_root"]
        if ffi_dir is None:
            ffi_dir = paths["ffi_dir"]
        if abi_dir is None:
            abi_dir = paths["abi_dir"]
    h = hashlib.sha256()
    seen: set[Path] = set()
    files: list[Path] = []
    for pat in ("*.cpp", "*.hpp", "*.h", "*.ver"):
        for p in sorted(ffi_dir.rglob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    for p in sorted(abi_dir.glob("*.h")):
        if p.is_file() and p not in seen:
            seen.add(p)
            files.append(p)
    files.sort(key=lambda p: str(p))
    for p in files:
        try:
            rel = str(p.relative_to(csrc_root_dir)) if csrc_root_dir is not None else p.name
        except ValueError:
            rel = p.name
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    jtag = _jax_version_tag() if jax_tag is None else jax_tag
    jltag = _jaxlib_abi_tag() if jaxlib_tag is None else jaxlib_tag
    norm_c = " ".join(str(x) for x in compile_flags)
    norm_l = " ".join(str(x) for x in link_flags)
    h.update(
        (
            f"ffi_abi:v{TC2_TRUNK_ABI_VERSION}|core:{core_digest}|arch:{arch_tag}"
            f"|cxx:{host_cxx_tag}|jax:{jtag}|jaxlib:{jltag}"
            f"|cflags:{norm_c}|lflags:{norm_l}"
        ).encode("utf-8")
    )
    h.update(b"|iso:jax-ffi-dso-v1,hidden,exclude-libs-ALL,ver-script,origin-rpath")
    return h.hexdigest()[:16]


def write_jax_ffi_manifest(
    so_path: Path,
    *,
    arch_tag: str,
    core_so_path: Path,
    core_digest: str,
    jax_tag: str | None = None,
    jaxlib_tag: str | None = None,
    ffi_digest: str | None = None,
    abi_version: int = TC2_TRUNK_ABI_VERSION,
) -> Path:
    """Write validated sidecar ``.manifest.json`` alongside ``libariax_formers_jax_ffi_*.so``."""
    raw_jtag = _jax_version_tag() if jax_tag is None else str(jax_tag)
    raw_jltag = _jaxlib_abi_tag() if jaxlib_tag is None else str(jaxlib_tag)
    mpath = core_manifest_path(so_path)
    _write_json_atomic(
        mpath,
        {
            "kind": "jax_ffi",
            "arch": arch_tag,
            "jax_tag": _sanitize_tag(raw_jtag),
            "jax_version": raw_jtag,
            "jaxlib_tag": raw_jltag,
            "core_digest": core_digest,
            "core_so_filename": core_so_path.name,
            "ffi_digest": ffi_digest or "",
            "abi_version": int(abi_version),
            "so_filename": so_path.name,
        },
    )
    return mpath


def _read_dso_sidecar(so_path: Path) -> dict[str, Any] | None:
    mpath = core_manifest_path(so_path)
    if not mpath.is_file():
        return None
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _detect_target_arch_tag_safe() -> str | None:
    try:
        from ariax_formers.core import cuda_env as _cuda_env

        cc = _cuda_env.cuda_compute_capability()
        if cc and len(cc) >= 2 and int(cc[0]) > 0:
            return arch_flags((int(cc[0]), int(cc[1])))[0]
    except Exception:
        pass
    return None


def _filter_so_candidates_clean(matches: Sequence[str]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for raw in sorted(matches):
        p = Path(raw)
        if p.name.endswith((".lock", ".tmp")):
            continue
        sp = str(p)
        if sp not in seen:
            seen.add(sp)
            out.append(p)
    return out


_FFI_NAME_RE = re.compile(r"^libariax_formers_jax_ffi_([^_]+)_([^_]+)_([0-9a-zA-Z]+)\.so$")


def select_core_so_compatible(
    directory: Path,
    *,
    arch_tag: str | None,
    expected_source_digest: str | None = None,
    abi_version: int = TC2_TRUNK_ABI_VERSION,
) -> Path | None:
    """Select a manifest-verified compatible core DSO from *directory* (never lexical ``matches[-1]``)."""
    if not arch_tag or not directory.is_dir():
        return None
    matches: list[str] = []
    for pat in (
        f"libariax_formers_core_{arch_tag}.so*",
        f"libariax_formers_core_{arch_tag}_*.so*",
        f"libariax_formers_core_{arch_tag}*.dylib",
    ):
        matches.extend(glob.glob(str(directory / pat)))
    cands = _filter_so_candidates_clean(matches)
    valid: list[Path] = []
    for cand in cands:
        sidecar = _read_dso_sidecar(cand)
        if sidecar is None:
            continue
        if sidecar.get("kind") != "core":
            continue
        if sidecar.get("arch") != arch_tag:
            continue
        try:
            if int(sidecar.get("abi_version", -1)) != int(abi_version):
                continue
        except (TypeError, ValueError):
            continue
        if expected_source_digest is not None and sidecar.get("source_only_digest") != expected_source_digest:
            continue
        valid.append(cand)
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    if expected_source_digest is None:
        # Refuse ambiguous selection without source_only_digest verification.
        return None
    return max(valid, key=lambda p: p.stat().st_mtime_ns if p.exists() else 0)


def resolve_core_so(
    explicit_path: str | Path | None = None,
    *,
    arch_tag: str | None = None,
    expected_source_digest: str | None = None,
    pkg_lib_dir: Path | None = None,
    cache_dir: Path | None = None,
    allow_device_probe: bool = True,
) -> Path | None:
    """Shared compatible-core DSO resolver for ``pairformer_ops`` and ``mpnn_ops``."""
    from ariax_formers.core import env as _afm_env

    eff_explicit = explicit_path
    if eff_explicit is None:
        env_override = _afm_env.get_env_str("AFM_CORE_SO", default=None)
        eff_explicit = env_override if env_override else None
    if eff_explicit is not None:
        p = Path(eff_explicit)
        if not p.is_file():
            return None
        sidecar = _read_dso_sidecar(p)
        if sidecar is not None:
            if sidecar.get("kind") not in (None, "core"):
                return None
            if arch_tag is not None and sidecar.get("arch") not in (None, arch_tag):
                return None
            if expected_source_digest is not None and sidecar.get("source_only_digest") != expected_source_digest:
                return None
        return p

    target_arch = (
        arch_tag
        if arch_tag is not None
        else (_detect_target_arch_tag_safe() if allow_device_probe else None)
    )
    eff_pkg_dir = _PACKAGED_LIB_DIR if pkg_lib_dir is None else Path(pkg_lib_dir)
    if eff_pkg_dir.is_dir():
        manifest_path = eff_pkg_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                core_candidates: list[Path] = []
                for entry in manifest.get("binaries", ()):
                    if not isinstance(entry, dict) or entry.get("kind") != "core":
                        continue
                    fname = entry.get("filename")
                    if not isinstance(fname, str) or Path(fname).name != fname:
                        continue
                    cand = eff_pkg_dir / fname
                    if not cand.is_file():
                        continue
                    if (
                        expected_source_digest is not None
                        and entry.get("source_only_digest") not in (None, expected_source_digest)
                    ):
                        continue
                    if target_arch is not None:
                        if entry.get("arch_tag") == target_arch:
                            return cand
                    else:
                        core_candidates.append(cand)
                if target_arch is None and len(core_candidates) == 1:
                    return core_candidates[0]
            except Exception:
                pass
        elif target_arch is not None:
            found = select_core_so_compatible(
                eff_pkg_dir,
                arch_tag=target_arch,
                expected_source_digest=expected_source_digest,
            )
            if found is not None:
                return found

    if target_arch is None:
        return None
    eff_cache_dir = (Path(_afm_env.cache_root()) / "cuda_trunk") if cache_dir is None else Path(cache_dir)
    if not eff_cache_dir.is_dir():
        return None
    exp_src = expected_source_digest
    if exp_src is None:
        try:
            exp_src = core_source_only_digest(arch_tag=target_arch)
        except Exception:
            exp_src = None
    return select_core_so_compatible(
        eff_cache_dir,
        arch_tag=target_arch,
        expected_source_digest=exp_src,
    )


def select_jax_ffi_so(
    matches: Sequence[str],
    *,
    arch_tag: str | None,
    jax_tag: str | None,
    expected_core_digest: str | None = None,
    expected_jaxlib_tag: str | None = None,
    abi_version: int = TC2_TRUNK_ABI_VERSION,
) -> Path | None:
    """Strictly select a JAX FFI DSO matching exact ``arch_tag``, ``jax_tag``, and metadata."""
    if not matches or not arch_tag or not jax_tag or jax_tag == "nojax":
        return None
    norm_jax_tag = _sanitize_tag(jax_tag)
    cands = _filter_so_candidates_clean(matches)
    matched: list[Path] = []
    for p in cands:
        m = _FFI_NAME_RE.match(p.name)
        if m is not None:
            if m.group(1) != arch_tag or m.group(2) != norm_jax_tag:
                continue
        else:
            if f"_{arch_tag}_" not in p.name or f"_{norm_jax_tag}_" not in p.name:
                continue
        sidecar = _read_dso_sidecar(p)
        if sidecar is not None:
            if sidecar.get("kind") != "jax_ffi":
                continue
            if sidecar.get("arch") != arch_tag:
                continue
            sc_jtag = sidecar.get("jax_tag") or _sanitize_tag(str(sidecar.get("jax_version", "")))
            if sc_jtag != norm_jax_tag:
                continue
            try:
                if int(sidecar.get("abi_version", -1)) != int(abi_version):
                    continue
            except (TypeError, ValueError):
                continue
            if expected_jaxlib_tag and sidecar.get("jaxlib_tag") and sidecar.get("jaxlib_tag") != expected_jaxlib_tag:
                continue
            if expected_core_digest is not None and sidecar.get("core_digest") != expected_core_digest:
                continue
            core_name = sidecar.get("core_so_filename")
            if isinstance(core_name, str) and core_name and Path(core_name).name == core_name:
                if not (p.parent / core_name).is_file():
                    continue
        elif expected_core_digest is not None:
            # Cannot confirm expected core digest without sidecar metadata.
            continue
        matched.append(p)
    if not matched:
        return None
    if len(matched) == 1:
        return matched[0]
    verified = [p for p in matched if _read_dso_sidecar(p) is not None]
    if verified:
        return max(verified, key=lambda p: p.stat().st_mtime_ns if p.exists() else 0)
    # Refuse ambiguous lexical matches[-1] selection across unidentified binaries.
    return None


def resolve_jax_ffi_so(
    explicit_path: str | Path | None = None,
    *,
    arch_tag: str | None = None,
    jax_tag: str | None = None,
    expected_core_digest: str | None = None,
    expected_jaxlib_tag: str | None = None,
    pkg_lib_dir: Path | None = None,
    cache_dir: Path | None = None,
    allow_device_probe: bool = True,
    allow_framework_import: bool = True,
) -> Path | None:
    """Shared compatible JAX FFI DSO resolver for ``pairformer_ops`` and ``mpnn_ops``."""
    from ariax_formers.core import env as _afm_env

    eff_explicit = explicit_path
    if eff_explicit is None:
        env_override = _afm_env.get_env_str("AFM_JAX_FFI_SO", default=None)
        eff_explicit = env_override if env_override else None
    target_arch = (
        arch_tag
        if arch_tag is not None
        else (_detect_target_arch_tag_safe() if allow_device_probe else None)
    )
    if jax_tag is not None:
        target_jax = _sanitize_tag(jax_tag)
    else:
        raw_jtag = _jax_version_tag() if allow_framework_import else _jax_version_tag_loaded()
        target_jax = _sanitize_tag(raw_jtag)
    eff_jaxlib = expected_jaxlib_tag
    if eff_jaxlib is None and "jax" in sys.modules:
        eff_jaxlib = _jaxlib_abi_tag() if allow_framework_import else _jaxlib_abi_tag_loaded()
    if eff_explicit is not None:
        p = Path(eff_explicit)
        if not p.is_file():
            return None
        sidecar = _read_dso_sidecar(p)
        if sidecar is not None:
            if sidecar.get("kind") not in (None, "jax_ffi"):
                return None
            if target_arch is not None and sidecar.get("arch") not in (None, target_arch):
                return None
            if target_jax not in ("", "nojax"):
                sc_jtag = sidecar.get("jax_tag") or _sanitize_tag(str(sidecar.get("jax_version", "")))
                if sc_jtag and sc_jtag != target_jax:
                    return None
            if expected_core_digest is not None and sidecar.get("core_digest") != expected_core_digest:
                return None
        return p

    eff_pkg_dir = _PACKAGED_LIB_DIR if pkg_lib_dir is None else Path(pkg_lib_dir)
    if eff_pkg_dir.is_dir():
        manifest_path = eff_pkg_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                exact_cands: list[Path] = []
                generic_cands: list[Path] = []
                for entry in manifest.get("binaries", ()):
                    if not isinstance(entry, dict) or entry.get("kind") != "jax_ffi":
                        continue
                    fname = entry.get("filename")
                    if not isinstance(fname, str) or Path(fname).name != fname:
                        continue
                    cand = eff_pkg_dir / fname
                    if not cand.is_file():
                        continue
                    ent_arch = entry.get("arch_tag")
                    if target_arch is not None and ent_arch not in (None, target_arch):
                        continue
                    ent_jax = entry.get("jax_version") or entry.get("jax_tag")
                    if ent_jax and target_jax not in ("", "nojax") and _sanitize_tag(str(ent_jax)) != target_jax:
                        continue
                    if expected_core_digest is not None and entry.get("core_digest") not in (None, expected_core_digest):
                        continue
                    if target_arch is not None and ent_arch == target_arch:
                        exact_cands.append(cand)
                    else:
                        generic_cands.append(cand)
                if len(exact_cands) == 1:
                    return exact_cands[0]
                if not exact_cands and len(generic_cands) == 1:
                    return generic_cands[0]
            except Exception:
                pass
        else:
            cand_names = (
                (f"libariax_formers_jax_ffi_{target_arch}.so", "libariax_formers_jax_ffi.so")
                if target_arch
                else ("libariax_formers_jax_ffi.so",)
            )
            for cname in cand_names:
                wheel_so = eff_pkg_dir / cname
                if wheel_so.is_file():
                    sidecar = _read_dso_sidecar(wheel_so)
                    if sidecar is None:
                        return wheel_so
                    if (
                        (target_arch is None or sidecar.get("arch") in (None, target_arch))
                        and (target_jax in ("", "nojax") or sidecar.get("jax_tag") in (None, target_jax))
                        and (expected_core_digest is None or sidecar.get("core_digest") == expected_core_digest)
                    ):
                        return wheel_so

    eff_cache_dir = (Path(_afm_env.cache_root()) / "cuda_trunk") if cache_dir is None else Path(cache_dir)
    if not eff_cache_dir.is_dir():
        return None
    matches = glob.glob(str(eff_cache_dir / "libariax_formers_jax_ffi*.so"))
    return select_jax_ffi_so(
        matches,
        arch_tag=target_arch,
        jax_tag=target_jax,
        expected_core_digest=expected_core_digest,
        expected_jaxlib_tag=eff_jaxlib,
    )


def prebuilt_trunk_libs(arch_tag: str) -> tuple[Path, Path] | None:
    """Resolve a complete core + JAX FFI DSO pair without importing a framework or compiler.

    Explicit ``AFM_CORE_SO`` / ``AFM_JAX_FFI_SO`` overrides must be supplied together.
    """
    core = os.environ.get("AFM_CORE_SO", "").strip()
    ffi = os.environ.get("AFM_JAX_FFI_SO", "").strip()
    if core or ffi:
        if not core or not ffi:
            raise ValueError("Set AFM_CORE_SO and AFM_JAX_FFI_SO together for the JAX trunk")
        pair = Path(core).resolve(), Path(ffi).resolve()
        for path in pair:
            if not path.is_file():
                raise FileNotFoundError(path)
        return pair

    base = _PACKAGED_LIB_DIR
    core_name = f"libariax_formers_core_{arch_tag}.so.{CORE_SONAME_MAJOR}"
    arch_ffi_name = f"libariax_formers_jax_ffi_{arch_tag}.so"
    core_path = arch_ffi_path = generic_ffi_path = None
    for entry in _wheel.wheel_entries(base, arch_tag):
        if entry.get("kind") == "core" and entry.get("arch_tag") == arch_tag:
            core_path = _wheel.verified_binary(base, entry, core_name)
        elif entry.get("kind") == "jax_ffi" and entry.get("arch_tag") in (None, arch_tag):
            audit = entry.get("audit")
            if isinstance(audit, dict) and any(
                dep.startswith("libariax_formers_core_") and dep != core_name
                for dep in audit.get("needed", ())
            ):
                continue
            fname = entry.get("filename")
            if fname == arch_ffi_name:
                arch_ffi_path = _wheel.verified_binary(base, entry, arch_ffi_name)
            elif fname == "libariax_formers_jax_ffi.so":
                generic_ffi_path = _wheel.verified_binary(base, entry, "libariax_formers_jax_ffi.so")
    ffi_path = arch_ffi_path or generic_ffi_path
    if core_path is None or ffi_path is None:
        return None
    return core_path, ffi_path


def load_trunk_library(so_path: Path | str) -> ctypes.CDLL:
    """Load a sealed trunk shared library with RTLD_LOCAL to prevent symbol interposition."""
    rtld_local = getattr(ctypes, "RTLD_LOCAL", 0)
    return ctypes.CDLL(str(so_path), mode=rtld_local)


def load_trunk_libs(core_so_path: Path | str, ffi_so_path: Path | str) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Load singleton ``core_lib`` FIRST and thin ``ffi_lib`` SECOND under RTLD_LOCAL."""
    core_lib = load_trunk_library(core_so_path)
    ffi_lib = load_trunk_library(ffi_so_path)
    return core_lib, ffi_lib


# ---------------------------------------------------------------------------
# Multi-GPU runtime registration keyed by (arch_tag, device_ordinal, op)
# ---------------------------------------------------------------------------

_REGISTRY_LOCK = threading.RLock()
_RUNTIME_REGISTRY: dict[tuple[str, int, str], Any] = {}


def register_runtime_op(arch_tag: str, device_ordinal: int, op: str, entry: Any) -> None:
    """Register a loaded op/target keyed by (arch_tag, device_ordinal, op)."""
    key = (str(arch_tag), int(device_ordinal), str(op))
    with _REGISTRY_LOCK:
        _RUNTIME_REGISTRY[key] = entry


def get_runtime_op(arch_tag: str, device_ordinal: int, op: str) -> Any | None:
    key = (str(arch_tag), int(device_ordinal), str(op))
    with _REGISTRY_LOCK:
        return _RUNTIME_REGISTRY.get(key)


def clear_runtime_registry() -> None:
    with _REGISTRY_LOCK:
        _RUNTIME_REGISTRY.clear()


# ---------------------------------------------------------------------------
# Lightweight CPU-only C++20 planner shared library builder
# ---------------------------------------------------------------------------

_PLANNER_LOCK = threading.RLock()
_PLANNER_LIB: ctypes.CDLL | None = None
_PLANNER_PATH: Path | None = None


def _packaged_planner_core(arch_tag: str | None = None) -> Path | None:
    """Return a SHA-256-verified packaged core DSO suitable for host tape planning."""
    base = _PACKAGED_LIB_DIR
    if not base.is_dir():
        return None
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != "ariax_formers.wheel_manifest.v1":
        return None
    entries = data.get("binaries")
    if not isinstance(entries, list):
        return None
    fallback: Path | None = None
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("kind") != "core":
            continue
        fname = entry.get("filename")
        if not isinstance(fname, str):
            continue
        verified = _wheel.verified_binary(base, entry, fname)
        if verified is None:
            continue
        if arch_tag is not None and entry.get("arch_tag") == arch_tag:
            return verified
        if fallback is None:
            fallback = verified
    return fallback


def build_planner_library(*, force: bool = False) -> Path:
    """Reuse the packaged/prebuilt core planner when available, or compile CPU C++20 planner."""
    if not force:
        env_core = os.environ.get("AFM_CORE_SO", "").strip()
        if env_core and Path(env_core).is_file():
            return Path(env_core)
        cc = (0, 0)
        try:
            from ariax_formers.core import cuda_env as _accel_cuda

            cc = _accel_cuda.cuda_compute_capability()
        except Exception:
            cc = (0, 0)
        arch_tag: str | None = None
        if cc != (0, 0):
            try:
                arch_tag, _ = arch_flags(cc)
                prebuilt = prebuilt_trunk_libs(arch_tag)
                if prebuilt is not None:
                    return prebuilt[0]
            except Exception:
                pass
        packaged_core = _packaged_planner_core(arch_tag)
        if packaged_core is not None:
            return packaged_core
    paths = _csrc_paths()
    src = paths["core_dir"] / "tc2_tape_planner.cpp"
    if not src.is_file():
        raise FileNotFoundError(
            f"Host tape planner source not found at {src} and no verified prebuilt core library is available."
        )
    is_linux = sys.platform.startswith("linux")
    suffix = ".so" if is_linux else (".dylib" if sys.platform == "darwin" else ".so")
    cxx = _find_host_cxx()
    cxx_tag = _compiler_abi_tag(cxx)
    flags = host_compile_flags(is_linux_elf=is_linux, is_shared=True, compiler=cxx)
    link_extra = (
        ["-Wl,--exclude-libs,ALL", f"-Wl,--version-script={paths['version_script']}"]
        if is_linux
        else []
    )
    digest = source_digest(
        root=paths["dir"],
        arch_tag=f"cpu-{platform.machine()}",
        host_cxx_tag=cxx_tag,
        cuda_tag="nocuda",
        jax_tag="planner",
        jaxlib_tag="planner",
        compile_flags=flags,
        link_flags=link_extra,
    )
    out_path = _cache_dir("cuda_trunk_planner") / f"libtc2_trunk_planner_{digest}{suffix}"
    if out_path.is_file() and not force:
        return out_path

    with _destination_lock(out_path):
        if out_path.is_file() and not force:
            return out_path
        with tempfile.NamedTemporaryFile(dir=str(out_path.parent), suffix=suffix, delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            cmd = [
                cxx,
                *flags,
                f"-I{paths['abi_dir']}",
                f"-I{paths['core_dir']}",
                str(src),
                *link_extra,
                "-o",
                str(tmp_path),
            ]
            proc = _run_bounded(cmd)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Host C++20 planner compile failed ({' '.join(cmd)}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return out_path


# ---------------------------------------------------------------------------
# Full CUDA trunk extension builder (split C++20 host + parallel C++17 nvcc)
# ---------------------------------------------------------------------------

_WAVE234_SM120_EXTRA_TUS = (
    "pairformer_megafuse_sm120a_tu.cu",
    "pairformer_mxfp8_sm120a_tu.cu",
)


def _discover_trunk_sources(arch_tag: str) -> tuple[list[Path], list[Path]]:
    """Return (host_cpp_files, device_cu_files) for the given arch."""
    paths = _csrc_paths()
    core_root = paths["dir"]
    core_dir = paths["core_dir"]
    host_cpps = sorted(core_dir.glob("*.cpp"))
    for subdir in ("engine", "ops_tables"):
        d = core_root / subdir
        if d.is_dir():
            host_cpps.extend(sorted(d.glob("*.cpp")))

    cu_files: list[Path] = []
    kernels_root = core_root / "kernels"
    if kernels_root.is_dir():
        common_dir = kernels_root / "common"
        if common_dir.is_dir():
            cu_files.extend(sorted(common_dir.glob("*_tu.cu")))
        family = "sm90a" if arch_tag == "sm90a" else "sm120a"
        arch_dir = kernels_root / family
        if arch_dir.is_dir():
            cu_files.extend(sorted(arch_dir.glob("*_tu.cu")))
        if family != "sm120a":
            sm120_dir = kernels_root / "sm120a"
            for name in _WAVE234_SM120_EXTRA_TUS:
                p = sm120_dir / name
                if p.is_file() and p not in cu_files:
                    cu_files.append(p)
    return host_cpps, cu_files


def _compile_host_tu(
    cxx: str,
    flags: list[str],
    cpp_path: Path,
    obj_dir: Path,
    *,
    obj_path: Path | None = None,
    extra_flags: Sequence[str] = (),
) -> tuple[Path, list[str], subprocess.CompletedProcess[str]]:
    target = Path(obj_path) if obj_path is not None else (obj_dir / f"host_{cpp_path.stem}.o")
    target.parent.mkdir(parents=True, exist_ok=True)
    if obj_path is not None:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent), prefix=f".{target.stem}.", suffix=".o", delete=False
        ) as tf:
            tmp_obj = Path(tf.name)
        try:
            cmd = [cxx, "-c", *flags, *extra_flags, str(cpp_path), "-o", str(tmp_obj)]
            proc = _run_bounded(cmd)
            if proc.returncode == 0:
                os.replace(tmp_obj, target)
            return target, cmd, proc
        finally:
            if tmp_obj.exists():
                try:
                    tmp_obj.unlink()
                except OSError:
                    pass
    cmd = [cxx, "-c", *flags, *extra_flags, str(cpp_path), "-o", str(target)]
    return target, cmd, _run_bounded(cmd)


def _compile_device_tu(
    nvcc: str,
    flags: list[str],
    cu_path: Path,
    obj_dir: Path,
    *,
    obj_path: Path | None = None,
    extra_flags: Sequence[str] = (),
) -> tuple[Path, list[str], subprocess.CompletedProcess[str]]:
    target = Path(obj_path) if obj_path is not None else (obj_dir / f"dev_{cu_path.stem}.o")
    target.parent.mkdir(parents=True, exist_ok=True)
    if obj_path is not None:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent), prefix=f".{target.stem}.", suffix=".o", delete=False
        ) as tf:
            tmp_obj = Path(tf.name)
        try:
            cmd = [nvcc, "-c", *flags, *extra_flags, str(cu_path), "-o", str(tmp_obj)]
            proc = _run_bounded(cmd)
            if proc.returncode == 0:
                os.replace(tmp_obj, target)
            return target, cmd, proc
        finally:
            if tmp_obj.exists():
                try:
                    tmp_obj.unlink()
                except OSError:
                    pass
    cmd = [nvcc, "-c", *flags, *extra_flags, str(cu_path), "-o", str(target)]
    return target, cmd, _run_bounded(cmd)


def _sanitize_tag(raw: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._+-") else "_" for ch in str(raw))


def _core_digest_from_path(core_so_path: Path) -> str:
    tail = core_so_path.stem.rsplit("_", 1)[-1]
    if len(tail) == 16 and all(c in "0123456789abcdef" for c in tail.lower()):
        return tail.lower()
    h = hashlib.sha256()
    h.update(core_so_path.name.encode("utf-8"))
    h.update(b"\x00")
    if core_so_path.is_file():
        h.update(core_so_path.read_bytes())
    return h.hexdigest()[:16]


def _core_build_spec(cc: tuple[int, int]) -> dict[str, Any]:
    """Compute portable flags and deterministic ``core_source_digest`` for ``cc``."""
    arch_tag, aflags = arch_flags(cc)
    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found; cannot build ariax_formers core CUDA library.")
    cxx = _find_host_cxx()
    is_linux = sys.platform.startswith("linux")
    use_no_gnu_unique = is_linux and compiler_supports_flag(cxx, "-fno-gnu-unique")
    paths = _csrc_paths()
    h_flags = [
        *host_compile_flags(
            is_linux_elf=is_linux, is_shared=False, compiler=cxx, use_no_gnu_unique=use_no_gnu_unique
        ),
        f"-I{paths['abi_dir']}",
        f"-I{paths['core_dir']}",
        "-DTC2_HAS_CUDA=1",
        "-DTC2_SM90_NO_TORCH=1",
        f"-DTC2_ARCH_ID={ARCH_IDS[arch_tag]}",
    ]
    for inc in _cuda_include_dirs(nvcc=nvcc):
        h_flags.append(f"-I{inc}")

    xcomp = "-fPIC,-fvisibility=hidden" + (",-fno-gnu-unique" if use_no_gnu_unique else "")
    d_flags = [
        "-O3",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "-DTC2_HAS_CUDA=1",
        "-ccbin",
        cxx,
        "-Xcompiler",
        xcomp,
        *aflags,
        f"-I{paths['abi_dir']}",
        f"-I{paths['core_dir']}",
        f"-I{paths['dir']}",
    ]
    for inc in _cuda_include_dirs(nvcc=nvcc):
        d_flags.append(f"-I{inc}")

    host_cxx_tag = f"{Path(cxx).name}|{_compiler_abi_tag(cxx)}"
    cuda_tag = _compiler_abi_tag(nvcc)
    cudart_args = _cuda_runtime_link_args(nvcc=nvcc)
    cuda_link_args = _cuda_lib_link_args(with_lt=False, nvcc=nvcc)
    l_preview = core_cuda_link_command(
        nvcc, aflags, [], Path("out.so"),
        host_cxx=cxx, is_linux_elf=is_linux, version_script=paths["version_script"],
        cudart_args=cudart_args, cuda_lib_args=cuda_link_args,
    )
    per_tu_tokens = [
        f"tu:{Path(src).name}={','.join(ef)}"
        for src in _discover_trunk_sources(arch_tag)[1]
        if (ef := device_tu_extra_flags(src, arch_tag))
    ]
    core_digest = core_source_digest(
        root=paths["dir"],
        arch_tag=arch_tag,
        host_cxx_tag=host_cxx_tag,
        cuda_tag=cuda_tag,
        compile_flags=[*h_flags, "--", *d_flags, *per_tu_tokens],
        link_flags=l_preview,
    )
    return {
        "arch_tag": arch_tag,
        "aflags": aflags,
        "nvcc": nvcc,
        "cxx": cxx,
        "is_linux": is_linux,
        "h_flags": h_flags,
        "d_flags": d_flags,
        "host_cxx_tag": host_cxx_tag,
        "cuda_tag": cuda_tag,
        "cudart_args": cudart_args,
        "cuda_link_args": cuda_link_args,
        "core_digest": core_digest,
    }


def compute_expected_core_digest(cc: tuple[int, int] | None = None) -> tuple[str, str]:
    """Return ``(arch_tag, core_digest)`` matching :func:`build_core_lib` deterministically."""
    if cc is None:
        from ariax_formers.core import cuda_env as _accel_cuda
        cc = _accel_cuda.cuda_compute_capability()
    arch_tag, _ = arch_flags(cc)
    pair = prebuilt_trunk_libs(arch_tag)
    if pair is not None:
        return arch_tag, _core_digest_from_path(pair[0])
    spec = _core_build_spec(cc)
    return spec["arch_tag"], spec["core_digest"]


def build_core_lib(
    cc: tuple[int, int] | None = None,
    *,
    force: bool = False,
    clean: bool | None = None,
    focus_tu: str | None = None,
    cache_root: Path | None = None,
    ptxas_verbose: bool = False,
    check_spill: bool = False,
) -> Path:
    """Build singleton ``libariax_formers_core_{arch}_{core_digest}.so`` (JAX-independent).

    Uses per-TU content-hash object caching under ``<cache_root>/obj/<arch>/``
    so single-kernel edits recompile only the affected TU(s) + transitive header dependents
    and relink in seconds. Pass ``clean=True`` (or ``AFM_BUILD_CLEAN=1``) for a clean
    rebuild, and ``focus_tu`` (or ``AFM_BUILD_FOCUS=<substr>``) to force-rebuild only
    matching TU(s) while reusing cached objects for everything else.
    """
    from ariax_formers.core import env as _afm_env

    eff_clean = _afm_env.get_env_bool("AFM_BUILD_CLEAN", default=False) if clean is None else bool(clean)
    eff_focus_raw = _afm_env.get_env_str("AFM_BUILD_FOCUS", default=None) if focus_tu is None else focus_tu
    eff_focus = eff_focus_raw.strip() if isinstance(eff_focus_raw, str) and eff_focus_raw.strip() else None
    eff_ptxas_v = bool(ptxas_verbose) or bool(check_spill) or _afm_env.get_env_bool("AFM_BUILD_PTXAS_V", default=False)

    if cc is None:
        from ariax_formers.core import cuda_env as _accel_cuda
        cc = _accel_cuda.cuda_compute_capability()
    if not (force or eff_clean or eff_focus or eff_ptxas_v):
        pair = prebuilt_trunk_libs(arch_flags(cc)[0])
        if pair is not None:
            return pair[0]
    spec = _core_build_spec(cc)
    arch_tag = spec["arch_tag"]
    aflags = spec["aflags"]
    nvcc = spec["nvcc"]
    cxx = spec["cxx"]
    is_linux = spec["is_linux"]
    h_flags = spec["h_flags"]
    d_flags = spec["d_flags"]
    host_cxx_tag = spec["host_cxx_tag"]
    cuda_tag = spec["cuda_tag"]
    cudart_args = spec["cudart_args"]
    cuda_link_args = spec["cuda_link_args"]
    core_digest = spec["core_digest"]

    host_cpps, cu_files = _discover_trunk_sources(arch_tag)
    so_path = _cache_dir("cuda_trunk") / f"libariax_formers_core_{arch_tag}_{core_digest}.so"
    if so_path.is_file() and not force and not eff_clean and not eff_focus and not check_spill:
        if not core_manifest_path(so_path).is_file():
            write_core_manifest(so_path, arch_tag=arch_tag, full_digest=core_digest)
        return so_path

    with _destination_lock(so_path):
        if so_path.is_file() and not force and not eff_clean and not eff_focus and not check_spill:
            if not core_manifest_path(so_path).is_file():
                write_core_manifest(so_path, arch_tag=arch_tag, full_digest=core_digest)
            return so_path
        obj_dir = _obj_cache_dir(arch_tag, cache_root=cache_root)
        if eff_clean:
            for stale in obj_dir.glob("*.o"):
                try:
                    stale.unlink()
                except OSError:
                    pass
        paths = _csrc_paths()
        local_incs = (paths["abi_dir"], paths["core_dir"], paths["dir"])
        tu_plan = plan_core_object_cache(
            host_cpps,
            cu_files,
            arch_tag=arch_tag,
            host_flags=h_flags,
            device_flags=d_flags,
            host_compiler_tag=host_cxx_tag,
            device_compiler_tag=cuda_tag,
            include_dirs=local_incs,
            cache_root=cache_root,
            focus_tu=eff_focus,
            clean=eff_clean,
            force=force,
        )
        to_compile = [item for item in tu_plan if item["compile"]]
        dev_extra_flags = ("--ptxas-options=-v",) if eff_ptxas_v else ()
        with tempfile.NamedTemporaryFile(dir=str(so_path.parent), suffix=".so", delete=False) as tf:
            tmp_so = Path(tf.name)
        try:
            errors: list[str] = []
            ptxas_stderr_chunks: list[str] = []
            if to_compile:
                workers = max(1, min(len(to_compile), _nvcc_jobs()))
                if not _afm_env.get_env_bool("AFM_QUIET", default=False) and not _afm_env.no_banner_enabled():
                    try:
                        sys.stderr.write(
                            f"[ariax-formers] Compiling native CUDA kernels for {arch_tag} "
                            f"({len(to_compile)} TUs across {workers} workers into {so_path.parent})...\n"
                        )
                        sys.stderr.flush()
                    except Exception:
                        pass
                ordered_compile = _sort_tus_lpt(to_compile)
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs: list[tuple[dict[str, Any], concurrent.futures.Future[Any]]] = []
                    for item in ordered_compile:
                        if item["kind"] == "host":
                            fut = pool.submit(
                                _compile_host_tu, cxx, h_flags, item["src"], obj_dir,
                                obj_path=item["obj_path"],
                            )
                        else:
                            tu_flags = (*dev_extra_flags, *item.get("extra_flags", ()))
                            fut = pool.submit(
                                _compile_device_tu, nvcc, d_flags, item["src"], obj_dir,
                                obj_path=item["obj_path"], extra_flags=tu_flags,
                            )
                        futs.append((item, fut))
                    for item, fut in futs:
                        _obj_path, cmd, proc = fut.result()
                        if proc.returncode != 0:
                            errors.append(f"Compile failed ({' '.join(cmd)}):\n{proc.stdout}\n{proc.stderr}")
                        elif item["kind"] == "device" and eff_ptxas_v and proc.stderr:
                            ptxas_stderr_chunks.append(proc.stderr)
            if errors:
                raise RuntimeError("\n\n".join(errors))
            if check_spill and ptxas_stderr_chunks:
                combined = "\n".join(ptxas_stderr_chunks)
                ok, offenders = check_ptxas_zero_spill(combined, allow_stack=True)
                if not ok:
                    detail = ", ".join(
                        f"{r['kernel']}(stores={r['spill_stores_bytes']}B,loads={r['spill_loads_bytes']}B)"
                        for r in offenders
                    )
                    raise RuntimeError(f"ptxas register spill check FAILED (>0 B): {detail}")
            if eff_ptxas_v and ptxas_stderr_chunks and not check_spill:
                sys.stderr.write("\n".join(ptxas_stderr_chunks) + "\n")
            objs = [str(item["obj_path"]) for item in tu_plan]
            link_cmd = core_cuda_link_command(
                nvcc, aflags, objs, tmp_so,
                soname=so_path.name,
                host_cxx=cxx,
                is_linux_elf=is_linux,
                version_script=paths["version_script"],
                cudart_args=cudart_args,
                cuda_lib_args=cuda_link_args,
            )
            lproc = _run_bounded(link_cmd)
            if lproc.returncode != 0:
                raise RuntimeError(
                    f"Core link failed ({' '.join(link_cmd)}):\nSTDOUT:\n{lproc.stdout}\nSTDERR:\n{lproc.stderr}"
                )
            os.replace(tmp_so, so_path)
            write_core_manifest(so_path, arch_tag=arch_tag, full_digest=core_digest)
        finally:
            if tmp_so.exists():
                try:
                    tmp_so.unlink()
                except OSError:
                    pass
    return so_path


def build_jax_ffi_lib(
    cc: tuple[int, int] | None = None,
    core_so_path: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Build thin host-only ``libariax_formers_jax_ffi_{arch}_{jax}_{ffi_digest}.so`` (NO nvcc)."""
    if cc is None:
        from ariax_formers.core import cuda_env as _accel_cuda
        cc = _accel_cuda.cuda_compute_capability()
    arch_tag, _ = arch_flags(cc)
    if core_so_path is None:
        if not force:
            pair = prebuilt_trunk_libs(arch_tag)
            if pair is not None:
                return pair[1]
        core_so_path = build_core_lib(cc=cc, force=force)
    elif not force:
        pair = prebuilt_trunk_libs(arch_tag)
        if pair is not None and Path(core_so_path).resolve() == pair[0]:
            return pair[1]
    core_so_path = Path(core_so_path).resolve()
    cxx = _find_host_cxx()
    is_linux = sys.platform.startswith("linux")
    use_no_gnu_unique = is_linux and compiler_supports_flag(cxx, "-fno-gnu-unique")
    paths = _csrc_paths()
    h_flags = [
        *host_compile_flags(
            is_linux_elf=is_linux, is_shared=False, compiler=cxx, use_no_gnu_unique=use_no_gnu_unique
        ),
        "-DTC2_HAS_CUDA=1",
        f"-DTC2_ARCH_ID={ARCH_IDS[arch_tag]}",
        f"-I{paths['abi_dir']}",
        *ffi_include_flags(),
    ]
    l_preview = jax_ffi_link_command(
        cxx, [], core_so_path, Path("out.so"),
        is_linux_elf=is_linux, version_script=paths["ffi_version_script"],
    )
    core_digest = _core_digest_from_path(core_so_path)
    jtag = _sanitize_tag(_jax_version_tag())
    ffi_digest = jax_ffi_source_digest(
        ffi_dir=paths["ffi_dir"],
        abi_dir=paths["abi_dir"],
        core_digest=core_digest,
        arch_tag=arch_tag,
        host_cxx_tag=f"{cxx}|{_compiler_abi_tag(cxx)}",
        jax_tag=_jax_version_tag(),
        jaxlib_tag=_jaxlib_abi_tag(),
        compile_flags=h_flags,
        link_flags=l_preview,
    )
    # Co-locate in the exact same directory as core_so_path so $ORIGIN resolves under RTLD_LOCAL.
    ffi_so_path = core_so_path.parent / f"libariax_formers_jax_ffi_{arch_tag}_{jtag}_{ffi_digest}.so"
    if ffi_so_path.is_file() and not force:
        return ffi_so_path

    with _destination_lock(ffi_so_path):
        if ffi_so_path.is_file() and not force:
            return ffi_so_path
        srcs = [
            paths["ffi_dir"] / "trunk_ffi.cpp",
            paths["ffi_dir"] / "pairformer_ffi.cpp",
            paths["ffi_dir"] / "afm_jax_mpnn_ffi.cpp",
        ]
        with tempfile.NamedTemporaryFile(dir=str(ffi_so_path.parent), suffix=".so", delete=False) as tf:
            tmp_so = Path(tf.name)
        try:
            with tempfile.TemporaryDirectory(dir=str(ffi_so_path.parent)) as obj_dir:
                obj_paths: list[str] = []
                for src in srcs:
                    obj_path, c_cmd, cproc = _compile_host_tu(cxx, h_flags, src, Path(obj_dir))
                    if cproc.returncode != 0:
                        raise RuntimeError(
                            f"JAX FFI compile failed ({' '.join(c_cmd)}):\nSTDOUT:\n{cproc.stdout}\nSTDERR:\n{cproc.stderr}"
                        )
                    obj_paths.append(str(obj_path))
                link_cmd = jax_ffi_link_command(
                    cxx, obj_paths, core_so_path, tmp_so,
                    is_linux_elf=is_linux, version_script=paths["ffi_version_script"],
                )
                lproc = _run_bounded(link_cmd)
                if lproc.returncode != 0:
                    raise RuntimeError(
                        f"JAX FFI link failed ({' '.join(link_cmd)}):\nSTDOUT:\n{lproc.stdout}\nSTDERR:\n{lproc.stderr}"
                    )
            os.replace(tmp_so, ffi_so_path)
            write_jax_ffi_manifest(
                ffi_so_path,
                arch_tag=arch_tag,
                core_so_path=core_so_path,
                core_digest=core_digest,
                jax_tag=_jax_version_tag(),
                jaxlib_tag=_jaxlib_abi_tag(),
                ffi_digest=ffi_digest,
            )
        finally:
            if tmp_so.exists():
                try:
                    tmp_so.unlink()
                except OSError:
                    pass
    return ffi_so_path


def build_trunk_libs(
    cc: tuple[int, int] | None = None,
    *,
    force: bool = False,
    clean: bool | None = None,
    focus_tu: str | None = None,
    ptxas_verbose: bool = False,
    check_spill: bool = False,
) -> tuple[Path, Path]:
    """Build (or reuse cached) Option-1 dual DSO pair ``(core_so, ffi_so)`` in one directory."""
    extra_core_kw: dict[str, Any] = {}
    if clean is not None:
        extra_core_kw["clean"] = clean
    if focus_tu is not None:
        extra_core_kw["focus_tu"] = focus_tu
    if ptxas_verbose:
        extra_core_kw["ptxas_verbose"] = ptxas_verbose
    if check_spill:
        extra_core_kw["check_spill"] = check_spill
    core_so = build_core_lib(cc=cc, force=force, **extra_core_kw)
    ffi_so = build_jax_ffi_lib(cc=cc, core_so_path=core_so, force=force)
    return core_so, ffi_so


def build_trunk_lib(
    cc: tuple[int, int] | None = None,
    *,
    force: bool = False,
) -> Path:
    """Build both split DSOs and return the ``jax_ffi`` shared library path."""
    _, ffi_so = build_trunk_libs(cc=cc, force=force)
    return ffi_so


def build_trunk_extension(
    cc: tuple[int, int] | None = None,
    *,
    with_ffi: bool = True,
    force: bool = False,
) -> Path:
    """Backward-compatible wrapper returning ``ffi_so`` (with_ffi=True) or ``core_so``."""
    if with_ffi:
        return build_trunk_lib(cc=cc, force=force)
    return build_core_lib(cc=cc, force=force)


# ---------------------------------------------------------------------------
# Exact ctypes mirrors of Tc2TapeSlice / Tc2BlockTapeDesc / Tc2TapePlan
# ---------------------------------------------------------------------------

class CTc2TapeSlice(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class CTc2BlockTapeDesc(ctypes.Structure):
    _fields_ = [
        ("block_offset", ctypes.c_uint64),
        ("block_bytes", ctypes.c_uint64),
        ("block_index", ctypes.c_uint32),
        ("save_mask", ctypes.c_uint32),
        ("tm_l_pad", ctypes.c_uint32),
        ("ta_s_pad", ctypes.c_uint32),
        ("tier_effective", ctypes.c_uint32),
        ("ta_y_cols", ctypes.c_uint32),
        ("opm_first", ctypes.c_uint8),
        ("db_atomic", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 6),
        ("pair_in", CTc2TapeSlice),
        ("msa_in", CTc2TapeSlice),
        ("z_bounds", CTc2TapeSlice * 5),
        ("msa_row_in", CTc2TapeSlice),
        ("msa_col_in", CTc2TapeSlice),
        ("msa_trans_in", CTc2TapeSlice),
        ("msa_trans_relu_1bit", CTc2TapeSlice),
        ("opm_in", CTc2TapeSlice),
        ("opm_left_proj", CTc2TapeSlice),
        ("opm_right_proj", CTc2TapeSlice),
        ("tm_tri", CTc2TapeSlice * 2),
        ("tm_st_in", CTc2TapeSlice * 2),
        ("tm_st_out", CTc2TapeSlice * 2),
        ("tm_ps", CTc2TapeSlice * 2),
        ("tm_gs", CTc2TapeSlice * 2),
        ("tm_planes", CTc2TapeSlice * 2),
        ("ta_o", CTc2TapeSlice * 2),
        ("ta_lse", CTc2TapeSlice * 2),
        ("ta_st_in", CTc2TapeSlice * 2),
        ("ta_qkvg", CTc2TapeSlice * 2),
        ("ta_bias", CTc2TapeSlice * 2),
        ("pt_relu_1bit", CTc2TapeSlice),
        ("ln_stats", CTc2TapeSlice * 5),
    ]

    @property
    def tape_fmt_mask(self) -> int:
        return int(self.reserved[0])

    @tape_fmt_mask.setter
    def tape_fmt_mask(self, val: int) -> None:
        self.reserved[0] = int(val) & 0xFF


class CTc2TapePlan(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("arch_id", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("N_msa", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("preset_requested", ctypes.c_uint32),
        ("preset_effective", ctypes.c_uint32),
        ("full_tier_blocks", ctypes.c_uint32),
        ("total_tape_bytes", ctypes.c_uint64),
        ("peak_scratch_bytes", ctypes.c_uint64),
        ("cublas_ws_bytes", ctypes.c_uint64),
        ("weight_slab_bytes", ctypes.c_uint64),
        ("rec0_carry_bytes", ctypes.c_uint64),
        ("safety_headroom_bytes", ctypes.c_uint64),
        ("estimated_total_vram_bytes", ctypes.c_uint64),
        ("plan_hash_u64", ctypes.c_uint64),
        ("fits_budget", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
        ("blocks", CTc2BlockTapeDesc * TC2_MAX_EVOFORMER_BLOCKS),
    ]

    @property
    def fp8_tape_mode(self) -> int:
        return int(self.reserved[0])

    @fp8_tape_mode.setter
    def fp8_tape_mode(self, val: int) -> None:
        self.reserved[0] = int(val) & 0xFF


class CTc2TapePlanRequest(ctypes.Structure):
    _fields_ = [
        ("arch_id", ctypes.c_uint32),
        ("L", ctypes.c_uint32),
        ("N_msa", ctypes.c_uint32),
        ("num_blocks", ctypes.c_uint32),
        ("preset", ctypes.c_uint32),
        ("custom_save_mask", ctypes.c_uint32),
        ("graded_full_blocks", ctypes.c_uint32),
        ("graded_high_preset", ctypes.c_uint32),
        ("total_vram_bytes", ctypes.c_uint64),
        ("free_vram_bytes", ctypes.c_uint64),
        ("workers_per_gpu", ctypes.c_uint32),
        ("num_resident_models", ctypes.c_uint32),
        ("multi_state_count", ctypes.c_uint32),
        ("opm_first", ctypes.c_uint8),
        ("ta_layout_mode", ctypes.c_uint8),
        ("ta_db_atomic_mode", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("reserved_jax_bytes", ctypes.c_uint64),
    ]

    @property
    def fp8_tape_mode(self) -> int:
        return int(self.reserved)

    @fp8_tape_mode.setter
    def fp8_tape_mode(self, val: int) -> None:
        self.reserved = int(val) & 0xFF


def _load_planner_lib() -> ctypes.CDLL:
    global _PLANNER_LIB, _PLANNER_PATH
    with _PLANNER_LOCK:
        if _PLANNER_LIB is not None:
            return _PLANNER_LIB
        path = build_planner_library()
        lib = load_trunk_library(path)
        lib.tc2_trunk_plan_tape.argtypes = [
            ctypes.POINTER(CTc2TapePlanRequest),
            ctypes.POINTER(CTc2TapePlan),
        ]
        lib.tc2_trunk_plan_tape.restype = ctypes.c_int
        lib.tc2_trunk_plan_tape_graded.argtypes = [
            ctypes.POINTER(CTc2TapePlanRequest),
            ctypes.c_uint32,
            ctypes.POINTER(CTc2TapePlan),
        ]
        lib.tc2_trunk_plan_tape_graded.restype = ctypes.c_int
        lib.tc2_trunk_verify_tape_plan.argtypes = [ctypes.POINTER(CTc2TapePlan)]
        lib.tc2_trunk_verify_tape_plan.restype = ctypes.c_int
        lib.tc2_trunk_status_str.argtypes = [ctypes.c_int]
        lib.tc2_trunk_status_str.restype = ctypes.c_char_p
        _PLANNER_PATH = path
        _PLANNER_LIB = lib
        return lib


@dataclass(frozen=True)
class TapePlanResult:
    status: int
    abi_version: int
    arch_id: int
    L: int
    N_msa: int
    num_blocks: int
    preset_requested: int
    preset_effective: int
    full_tier_blocks: int
    total_tape_bytes: int
    peak_scratch_bytes: int
    cublas_ws_bytes: int
    weight_slab_bytes: int
    rec0_carry_bytes: int
    safety_headroom_bytes: int
    estimated_total_vram_bytes: int
    plan_hash_u64: int
    fits_budget: bool
    raw_plan: CTc2TapePlan
    fp8_tape_mode: int = 0


_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1


def _check_uint(name: str, value: Any, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer (got {type(value).__name__})")
    if value < 0 or value > max_value:
        raise OverflowError(f"{name}={value} out of range [0, {max_value}]")
    return value


def plan_trunk_tape(
    *,
    arch_id: int | str,
    L: int,
    N_msa: int = 1,
    num_blocks: int = 48,
    preset: int = TC2_TAPE_TIER_AUTO,
    total_vram_bytes: int,
    free_vram_bytes: int = 0,
    workers_per_gpu: int = 1,
    num_resident_models: int = 5,
    multi_state_count: int = 1,
    reserved_jax_bytes: int = 0,
    custom_save_mask: int = 0,
    graded_full_blocks: int = 0,
    graded_high_preset: int = 0,
    high_save_mask: int = 0,
    opm_first: bool = True,
    use_f1_or_split: bool | None = None,
    db_atomic: bool | None = None,
    fp8_tape_mode: int = 0,
) -> TapePlanResult:
    """Invoke the exact C++20 tc2_trunk_plan_tape planner via ctypes before JIT compile."""
    aid = ARCH_IDS[arch_id] if isinstance(arch_id, str) else arch_id
    if not isinstance(opm_first, bool):
        raise TypeError(f"opm_first must be bool (got {type(opm_first).__name__})")
    if use_f1_or_split is not None and not isinstance(use_f1_or_split, bool):
        raise TypeError(f"use_f1_or_split must be bool or None (got {type(use_f1_or_split).__name__})")
    if db_atomic is not None and not isinstance(db_atomic, bool):
        raise TypeError(f"db_atomic must be bool or None (got {type(db_atomic).__name__})")
    if use_f1_or_split is False:
        raise ValueError(
            "Legacy 520-column TriAttn layout mode has been removed; "
            "use_f1_or_split must be True or None"
        )
    ta_layout_mode = 0 if use_f1_or_split is None else 1
    ta_db_atomic_mode = 0 if db_atomic is None else (1 if db_atomic else 2)
    req = CTc2TapePlanRequest(
        arch_id=_check_uint("arch_id", aid, _UINT32_MAX),
        L=_check_uint("L", L, _UINT32_MAX),
        N_msa=_check_uint("N_msa", N_msa, _UINT32_MAX),
        num_blocks=_check_uint("num_blocks", num_blocks, _UINT32_MAX),
        preset=_check_uint("preset", preset, _UINT32_MAX),
        custom_save_mask=_check_uint("custom_save_mask", custom_save_mask, _UINT32_MAX),
        graded_full_blocks=_check_uint("graded_full_blocks", graded_full_blocks, _UINT32_MAX),
        graded_high_preset=_check_uint("graded_high_preset", graded_high_preset, _UINT32_MAX),
        total_vram_bytes=_check_uint("total_vram_bytes", total_vram_bytes, _UINT64_MAX),
        free_vram_bytes=_check_uint("free_vram_bytes", free_vram_bytes, _UINT64_MAX),
        workers_per_gpu=_check_uint("workers_per_gpu", workers_per_gpu, _UINT32_MAX),
        num_resident_models=_check_uint("num_resident_models", num_resident_models, _UINT32_MAX),
        multi_state_count=_check_uint("multi_state_count", multi_state_count, _UINT32_MAX),
        opm_first=1 if opm_first else 0,
        ta_layout_mode=ta_layout_mode,
        ta_db_atomic_mode=ta_db_atomic_mode,
        reserved=_check_uint("fp8_tape_mode", fp8_tape_mode, 255),
        reserved_jax_bytes=_check_uint("reserved_jax_bytes", reserved_jax_bytes, _UINT64_MAX),
    )
    out = CTc2TapePlan()
    lib = _load_planner_lib()
    hm = _check_uint("high_save_mask", high_save_mask, _UINT32_MAX)
    if hm != 0:
        st = int(lib.tc2_trunk_plan_tape_graded(ctypes.byref(req), ctypes.c_uint32(hm), ctypes.byref(out)))
    else:
        st = int(lib.tc2_trunk_plan_tape(ctypes.byref(req), ctypes.byref(out)))
    return TapePlanResult(
        status=st,
        abi_version=int(out.abi_version),
        arch_id=int(out.arch_id),
        L=int(out.L),
        N_msa=int(out.N_msa),
        num_blocks=int(out.num_blocks),
        preset_requested=int(out.preset_requested),
        preset_effective=int(out.preset_effective),
        full_tier_blocks=int(out.full_tier_blocks),
        total_tape_bytes=int(out.total_tape_bytes),
        peak_scratch_bytes=int(out.peak_scratch_bytes),
        cublas_ws_bytes=int(out.cublas_ws_bytes),
        weight_slab_bytes=int(out.weight_slab_bytes),
        rec0_carry_bytes=int(out.rec0_carry_bytes),
        safety_headroom_bytes=int(out.safety_headroom_bytes),
        estimated_total_vram_bytes=int(out.estimated_total_vram_bytes),
        plan_hash_u64=int(out.plan_hash_u64),
        fits_budget=bool(out.fits_budget),
        raw_plan=out,
        fp8_tape_mode=int(out.reserved[0]),
    )


def verify_tape_plan(plan: TapePlanResult | CTc2TapePlan) -> int:
    """Invoke the C++20 IntervalLivenessVerifier against a materialized plan."""
    raw = plan.raw_plan if isinstance(plan, TapePlanResult) else plan
    lib = _load_planner_lib()
    return int(lib.tc2_trunk_verify_tape_plan(ctypes.byref(raw)))


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build Ariax Formers CUDA core + JAX FFI libraries.")
    parser.add_argument("--cc", default=None, help="Compute capability as M.m (e.g. 9.0, 12.0).")
    parser.add_argument("--focus-tu", default=None, help="Substring(s) (comma-separated) of TU(s) to rebuild.")
    parser.add_argument("--clean", action="store_true", help="Clear arch obj_cache and rebuild all TUs.")
    parser.add_argument("--force", action="store_true", help="Force rebuild bypassing cached .so/.o.")
    parser.add_argument("--ptxas-v", action="store_true", help="Pass --ptxas-options=-v to nvcc.")
    parser.add_argument("--check-spill", action="store_true", help="Fail if any compiled kernel spills >0 B.")
    parser.add_argument("--core-only", action="store_true", help="Build only libariax_formers_core_*.so.")
    args = parser.parse_args(argv)

    cc: tuple[int, int] | None = None
    if args.cc:
        parts = args.cc.split(".")
        if len(parts) != 2:
            raise ValueError(f"Expected --cc M.m, got {args.cc!r}")
        cc = (int(parts[0]), int(parts[1]))

    if args.core_only:
        core_so = build_core_lib(
            cc=cc,
            force=args.force,
            clean=True if args.clean else None,
            focus_tu=args.focus_tu,
            ptxas_verbose=args.ptxas_v,
            check_spill=args.check_spill,
        )
        print(core_so)
        return 0
    core_so, ffi_so = build_trunk_libs(
        cc=cc,
        force=args.force,
        clean=True if args.clean else None,
        focus_tu=args.focus_tu,
        ptxas_verbose=args.ptxas_v,
        check_spill=args.check_spill,
    )
    print(f"core_so={core_so}\nffi_so={ffi_so}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
