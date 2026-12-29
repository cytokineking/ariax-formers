# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Command-line entrypoints for ``ariax-formers`` and ``ariax-accel``."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import site
import sys
import sysconfig
from typing import Mapping, Sequence

import ariax_formers as afm
from ariax_formers.core import backends as afm_backends, env as afm_env
from ariax_formers.core.paths import hook_dir

AUTOLOAD_PTH_NAME = "ariax_formers_autoload.pth"

AUTOLOAD_PTH_CONTENT = (
    "# ariax-formers zero-touch lazy autoloader (managed by `ariax-formers activate/deactivate`)\n"
    "# Deactivate permanently: `ariax-formers deactivate` | Bypass once: AFM_DISABLE=1\n"
    "# Zero eager jax/torch/accelerator init: registers sys.meta_path hook only.\n"
    "import os; exec('try:\\n import os, importlib.util\\n if os.environ.get(\"AFM_DISABLE\", \"\").strip().lower() not in (\"1\", \"true\", \"yes\", \"on\"):\\n  _s = importlib.util.find_spec(\"ariax_formers._hook.sitecustomize\") if importlib.util.find_spec(\"ariax_formers\") is not None else None\\n  if _s is not None:\\n   __import__(\"ariax_formers._hook.sitecustomize\", fromlist=[\"install_lazy_hooks\"]).install_lazy_hooks(default_auto=True)\\nexcept Exception:\\n pass', {})\n"
)

_EMBEDDED_PATH_RE = re.compile(r"os\.path\.join\((['\"])([^'\"]+)\1,\s*['\"]ariax_formers['\"]\)")


def _build_autoload_pth_content(pkg_parent: Path | None = None) -> str:
    if pkg_parent is None:
        return AUTOLOAD_PTH_CONTENT
    parent_str = str(pkg_parent.resolve())
    # Note: keep the .pth entry on a single `import ...` line for CPython
    # site.addpackage, executing inside an isolated dict so PEP 420 / startup
    # issues are safely ignored without crashing Python startup.
    inner = (
        "try:\n"
        " import os, sys, importlib.util\n"
        ' if os.environ.get("AFM_DISABLE", "").strip().lower() not in ("1", "true", "yes", "on"):\n'
        '  try:\n'
        '   _s = importlib.util.find_spec("ariax_formers._hook.sitecustomize")\n'
        '  except ModuleNotFoundError:\n'
        '   _s = None\n'
        f'  if _s is None and {parent_str!r} not in sys.path and os.path.isdir(os.path.join({parent_str!r}, "ariax_formers")):\n'
        f"   sys.path.append({parent_str!r})\n"
        '   try:\n'
        '    _s = importlib.util.find_spec("ariax_formers._hook.sitecustomize")\n'
        '   except ModuleNotFoundError:\n'
        '    _s = None\n'
        "  if _s is not None:\n"
        '   __import__("ariax_formers._hook.sitecustomize", fromlist=["install_lazy_hooks"]).install_lazy_hooks(default_auto=True)\n'
        "except Exception:\n"
        " pass"
    )
    return (
        "# ariax-formers zero-touch lazy autoloader (managed by `ariax-formers activate/deactivate`)\n"
        "# Deactivate permanently: `ariax-formers deactivate` | Bypass once: AFM_DISABLE=1\n"
        "# Zero eager jax/torch/accelerator init: registers sys.meta_path hook only.\n"
        f"import os; exec({inner!r}, {{}})\n"
    )


def _resolved_sys_path_set() -> set[Path]:
    out: set[Path] = set()
    for entry in sys.path:
        if not entry:
            continue
        try:
            out.add(Path(entry).resolve())
        except OSError:
            continue
    return out


def _user_site_path() -> Path | None:
    try:
        us = site.getusersitepackages()
        return Path(us).resolve() if us else None
    except Exception:
        return None


def _is_path_in_sys_path(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return resolved in _resolved_sys_path_set()


def _inspect_pth_hook(pth_path: Path) -> tuple[bool, bool, str]:
    """Inspect a ``.pth`` file and return ``(hook_valid, pkg_discoverable, reason)``."""
    try:
        text = pth_path.read_text(encoding="utf-8")
    except OSError:
        return False, False, "hook_unreadable"

    exec_lines = [
        ln
        for ln in text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#") and ln.startswith(("import ", "import\t"))
    ]
    if not exec_lines:
        return False, False, "hook_missing_or_commented"

    hook_valid = False
    syntax_failed = False
    matched_line = ""
    for line in exec_lines:
        try:
            tree = ast.parse(line, filename=str(pth_path), mode="exec")
        except SyntaxError:
            syntax_failed = True
            continue
        trees_to_scan: list[tuple[ast.AST, str]] = [(tree, line)]
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "exec"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                inner_src = node.args[0].value
                try:
                    trees_to_scan.append((ast.parse(inner_src, filename=str(pth_path), mode="exec"), inner_src))
                except SyntaxError:
                    syntax_failed = True
        for scan_tree, scan_src in trees_to_scan:
            has_hook_mod = False
            has_install_call = False
            for node in ast.walk(scan_tree):
                if isinstance(node, ast.Constant) and node.value == "ariax_formers._hook.sitecustomize":
                    has_hook_mod = True
                elif isinstance(node, ast.Call):
                    fn = node.func
                    if (isinstance(fn, ast.Attribute) and fn.attr == "install_lazy_hooks") or (
                        isinstance(fn, ast.Name) and fn.id == "install_lazy_hooks"
                    ):
                        has_install_call = True
            if has_hook_mod and has_install_call:
                hook_valid = True
                matched_line = scan_src
                break
        if hook_valid:
            break

    if not hook_valid:
        return False, False, "hook_syntax_error" if syntax_failed else "hook_missing_install_call"

    m = _EMBEDDED_PATH_RE.search(matched_line)
    if m:
        candidate = Path(m.group(2)) / "ariax_formers"
        if (candidate / "_hook" / "sitecustomize.py").is_file():
            return True, True, "ok"
        # Check if an installed copy is available on an active site directory even if the embedded checkout moved.
        spec = importlib.util.find_spec("ariax_formers._hook.sitecustomize")
        if spec is not None and spec.origin is not None:
            try:
                spec_path = Path(spec.origin).resolve()
                site_roots: list[Path] = []
                for d in site.getsitepackages():
                    site_roots.append(Path(d).resolve())
                us = _user_site_path()
                if us is not None and site.ENABLE_USER_SITE:
                    site_roots.append(us)
                if any(spec_path.is_relative_to(r) for r in site_roots):
                    return True, True, "ok"
            except Exception:
                pass
        return True, False, "package_not_discoverable"

    if importlib.util.find_spec("ariax_formers._hook.sitecustomize") is not None:
        return True, True, "ok"
    return True, False, "package_not_discoverable"


def _pth_package_discoverable(pth_path: Path) -> bool:
    hook_valid, pkg_ok, _ = _inspect_pth_hook(pth_path)
    return bool(hook_valid and pkg_ok)


def _resolve_site_packages(
    *,
    user: bool = False,
    site_packages: str | None = None,
    require_active: bool = False,
) -> Path:
    if site_packages:
        return Path(site_packages).expanduser().resolve()
    if user:
        if require_active and not site.ENABLE_USER_SITE:
            raise RuntimeError(
                "User site-packages is disabled in this Python environment "
                "(site.ENABLE_USER_SITE is False). Run `ariax-formers activate` without --user "
                "or pass an active --site-packages directory."
            )
        user_site = _user_site_path()
        if user_site is None:
            raise RuntimeError("Unable to determine user site-packages directory.")
        if require_active and user_site.exists() and not _is_path_in_sys_path(user_site):
            raise RuntimeError(
                f"User site-packages directory {user_site} is not active on sys.path. "
                "Run `ariax-formers activate` without --user or pass an active --site-packages directory."
            )
        return user_site
    paths = sysconfig.get_paths()
    purelib = paths.get("purelib") or paths.get("platlib")
    if purelib:
        return Path(purelib).resolve()
    candidates = site.getsitepackages()
    if candidates:
        return Path(candidates[0]).resolve()
    raise RuntimeError("Unable to determine active site-packages directory.")


def _autoloader_status(*, user: bool = False, site_packages: str | None = None) -> dict[str, object]:
    checked: list[tuple[Path, str]] = []
    user_site = _user_site_path()
    if site_packages:
        p = Path(site_packages).expanduser().resolve() / AUTOLOAD_PTH_NAME
        checked.append((p, "custom"))
    elif user:
        if user_site is not None:
            checked.append((user_site / AUTOLOAD_PTH_NAME, "user"))
    else:
        seen: set[Path] = set()
        raw_entries: list[tuple[str, str]] = []
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            if paths.get(key):
                raw_entries.append((paths[key], "system"))
        try:
            for d in site.getsitepackages():
                raw_entries.append((d, "system"))
        except Exception:
            pass
        if user_site is not None:
            raw_entries.append((str(user_site), "user"))
        for d, scope in raw_entries:
            p = Path(d).resolve() / AUTOLOAD_PTH_NAME
            if p not in seen:
                seen.add(p)
                checked.append((p, scope))

    active_dirs = _resolved_sys_path_set()
    entries: list[dict[str, object]] = []
    found: list[str] = []
    operational_paths: list[str] = []
    uninstall_cmds: list[str] = []
    for p, scope in checked:
        if not p.is_file():
            continue
        parent = p.parent.resolve()
        in_sys_path = parent in active_dirs
        is_user_dir = scope == "user" or (user_site is not None and parent == user_site)
        if getattr(sys.flags, "no_site", 0):
            active_site_dir = False
            inactive_reason = "site_disabled"
        elif is_user_dir:
            active_site_dir = bool(site.ENABLE_USER_SITE and in_sys_path)
            inactive_reason = (
                "user_site_disabled"
                if not site.ENABLE_USER_SITE
                else ("user_site_not_in_sys_path" if not in_sys_path else "")
            )
        else:
            active_site_dir = in_sys_path
            inactive_reason = "site_dir_not_in_sys_path" if not in_sys_path else ""
        hook_valid, pkg_ok, hook_reason = _inspect_pth_hook(p)
        is_op = bool(active_site_dir and hook_valid and pkg_ok)
        if scope == "user":
            uninstall_cmd = "ariax-formers disable --user"
        elif scope == "custom":
            uninstall_cmd = f"ariax-formers disable --site-packages {parent}"
        else:
            uninstall_cmd = "ariax-formers disable"
        if not inactive_reason and not is_op:
            inactive_reason = hook_reason

        found.append(str(p))
        if is_op:
            operational_paths.append(str(p))
        if uninstall_cmd not in uninstall_cmds:
            uninstall_cmds.append(uninstall_cmd)
        entries.append(
            {
                "path": str(p),
                "scope": scope,
                "active_site_dir": active_site_dir,
                "hook_valid": hook_valid,
                "package_discoverable": pkg_ok,
                "operational": is_op,
                "reason": "ok" if is_op else inactive_reason,
                "uninstall_command": uninstall_cmd,
            }
        )

    return {
        "enabled": bool(found),
        "installed": bool(found),
        "operational": bool(operational_paths),
        "paths": found,
        "operational_paths": operational_paths,
        "uninstall_commands": uninstall_cmds,
        "entries": entries,
        "checked": [str(p) for p, _ in checked],
    }


def _validate_strict_targets(targets: str) -> None:
    raw = str(targets or "").strip()
    if not raw or raw.lower() in {"auto", "all", "*"}:
        return
    requested = {t.strip().lower() for t in raw.split(",") if t.strip()}
    if not requested:
        return
    from ariax_formers._hook.sitecustomize import _KNOWN_BUILTINS

    unknown = sorted(requested - _KNOWN_BUILTINS)
    if unknown:
        raise ValueError(f"unknown target(s): {', '.join(unknown)}")


def _maybe_configure_metal_before_jax(env: dict[str, str]) -> None:
    """Populate pre-JAX Metal env vars in *env* without mutating parent ``os.environ``."""
    if env.get("AFM_DISABLE", "").strip().lower() in ("1", "true", "yes", "on"):
        return
    if "jax" in sys.modules:
        return
    req = (env.get("AFM_BACKEND") or "auto").strip().lower() or "auto"
    should_run = req == "metal"
    if not should_run and req == "auto":
        import platform

        should_run = (
            sys.platform == "darwin"
            and platform.machine().lower() in ("arm64", "aarch64")
            and importlib.util.find_spec("metaljax") is not None
        )
    if not should_run:
        return
    saved_env = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(env)
        from ariax_formers.metal import _apple as metal_apple

        metal_apple.configure_before_jax()
        for k, v in os.environ.items():
            if env.get(k) != v:
                env[k] = v
    except Exception:
        pass
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


def build_accel_env(
    base_env: Mapping[str, str] | None = None,
    *,
    targets: str = "auto",
    backend: str | None = None,
    precision: str | None = None,
    strict: bool = False,
    verbose: bool | None = None,
    verify: bool = False,
) -> dict[str, str]:
    """Construct child-process environment activating zero-patch auto-patching."""
    env = dict(os.environ if base_env is None else base_env)
    if strict:
        _validate_strict_targets(targets)
    hook_path = str(hook_dir())
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p and p != hook_path]
    env["PYTHONPATH"] = os.pathsep.join([hook_path, *parts])
    env["AFM_AUTO_PATCH"] = targets
    if backend is not None:
        env["AFM_BACKEND"] = afm_backends.validate_backend_name(backend, strict=True)
    if precision is not None:
        env["AFM_PRECISION"] = afm_backends.validate_precision_name(precision, strict=True)
    if strict:
        env["AFM_AUTO_PATCH_STRICT"] = "1"
    if verbose is not None:
        env["AFM_VERBOSE"] = "1" if verbose else "0"
    if verify:
        env["AFM_VERIFY"] = "1"
    _maybe_configure_metal_before_jax(env)
    return env


def main_accel(argv: Sequence[str] | None = None) -> int:
    """``ariax-accel [--backend ...] [--precision ...] [--strict] [--verbose] [--verify] <cmd> [args...]``."""
    accel_epilog = (
        "Examples:\n"
        "  ariax-accel colabfold_batch in.fa out/\n"
        "  ariax-accel --backend metal colabfold_batch in.fa out/\n"
        "  ariax-accel --precision fast --verbose boltz predict job.yaml\n"
        "\n"
        "Environment:\n"
        "  AFM_DISABLE=1     Bypass acceleration for a single run\n"
        "  AFM_NO_BANNER=1   Suppress the startup banner\n"
        "\n"
        "License: LicenseRef-AriaxBio-SAL-1.1 (AI agent policy: AGENTS.md)"
    )
    parser = argparse.ArgumentParser(
        prog="ariax-accel",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Run an unmodified Python folding/design command with zero-patch\n"
            "ariax-formers Layer-2 neural-network module acceleration enabled\n"
            "(CUDA, Metal, TPU)."
        ),
        epilog=accel_epilog,
    )
    parser.add_argument(
        "--targets",
        default="auto",
        help="Comma-separated plugin names to auto-patch (default: auto).",
    )
    parser.add_argument(
        "--backend",
        choices=afm_backends.VALID_BACKENDS,
        default=None,
        help="Accelerator backend override (auto|cuda|metal|tpu).",
    )
    parser.add_argument(
        "--precision",
        choices=afm_backends.VALID_PRECISIONS,
        default=None,
        help="Numerical precision mode override (exact|fast|big).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail fast instead of failing open if a plugin cannot activate.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Emit a one-line activation banner on the first accelerated forward pass.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Enable runtime output-structure verification (AFM_VERIFY=1).",
    )
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="Print the computed environment delta and exit without executing.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Target executable and arguments (e.g. colabfold_batch in.fa out/).",
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)
    cmd = list(ns.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    base_env = dict(os.environ)
    try:
        env = build_accel_env(
            base_env,
            targets=ns.targets,
            backend=ns.backend,
            precision=ns.precision,
            strict=ns.strict,
            verbose=True if ns.verbose else None,
            verify=bool(ns.verify),
        )
    except ValueError as exc:
        print(f"ariax-accel: --strict: {exc}", file=sys.stderr)
        return 2
    if ns.print_env:
        payload: dict[str, str] = {
            "PYTHONPATH": env["PYTHONPATH"],
            "AFM_AUTO_PATCH": env["AFM_AUTO_PATCH"],
            "AFM_AUTO_PATCH_STRICT": env.get("AFM_AUTO_PATCH_STRICT", "0"),
        }
        for key, val in sorted(env.items()):
            if base_env.get(key) != val:
                payload[key] = val
        print(json.dumps(payload, indent=2))
        return 0

    if not cmd:
        parser.error("missing target command (example: ariax-accel colabfold_batch input.fa out)")

    exe = shutil.which(cmd[0], path=env.get("PATH"))
    if exe is None:
        print(f"ariax-accel: command not found: {cmd[0]}", file=sys.stderr)
        return 127

    os.execvpe(exe, cmd, env)
    return 0  # unreachable


accel_main = main_accel


def _cmd_activate(ns: argparse.Namespace) -> int:
    invoked = getattr(ns, "command", "activate") or "activate"
    try:
        target_dir = _resolve_site_packages(
            user=ns.user,
            site_packages=ns.site_packages,
            require_active=True,
        )
    except RuntimeError as exc:
        print(f"ariax-formers {invoked} failed: {exc}", file=sys.stderr)
        return 1
    pth_path = target_dir / AUTOLOAD_PTH_NAME
    pkg_parent = Path(afm.__file__).resolve().parent.parent
    embed_parent = None if pkg_parent == target_dir.resolve() else pkg_parent
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        pth_path.write_text(_build_autoload_pth_content(embed_parent), encoding="utf-8")
    except PermissionError:
        print(
            f"ariax-formers {invoked} failed: site-packages is read-only ({target_dir}); "
            "use ariax-accel <cmd> or a writable virtualenv.",
            file=sys.stderr,
        )
        return 1
    if ns.user:
        deactivate_cmd = "ariax-formers deactivate --user"
    elif ns.site_packages:
        deactivate_cmd = f"ariax-formers deactivate --site-packages {target_dir}"
    else:
        deactivate_cmd = "ariax-formers deactivate"
    if getattr(ns, "json", False):
        print(
            json.dumps(
                {
                    "action": "activate",
                    "path": str(pth_path),
                    "site_packages": str(target_dir),
                    "persistent": True,
                    "deactivate_command": deactivate_cmd,
                    "bypass_env": "AFM_DISABLE=1",
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(f"ariax-formers autoloader activated: {pth_path}")
        print(
            "  Auto-acceleration persists in the active virtualenv "
            f"(site-packages/{AUTOLOAD_PTH_NAME})."
        )
        print(f"  Remove anytime: {deactivate_cmd}  |  Bypass per-run: AFM_DISABLE=1")
    return 0


def _cmd_deactivate(ns: argparse.Namespace) -> int:
    invoked = getattr(ns, "command", "deactivate") or "deactivate"
    try:
        target_dir = _resolve_site_packages(
            user=ns.user,
            site_packages=ns.site_packages,
            require_active=False,
        )
    except RuntimeError as exc:
        print(f"ariax-formers {invoked} failed: {exc}", file=sys.stderr)
        return 1
    pth_path = target_dir / AUTOLOAD_PTH_NAME
    removed = False
    try:
        if pth_path.exists():
            pth_path.unlink()
            removed = True
    except PermissionError:
        print(
            f"ariax-formers {invoked} failed: site-packages is read-only ({target_dir}); "
            "use ariax-accel <cmd> or a writable virtualenv.",
            file=sys.stderr,
        )
        return 1
    if getattr(ns, "json", False):
        print(
            json.dumps(
                {
                    "action": "deactivate",
                    "path": str(pth_path),
                    "site_packages": str(target_dir),
                    "removed": removed,
                },
                indent=2,
                sort_keys=True,
            )
        )
    elif removed:
        print(f"ariax-formers autoloader deactivated: removed {pth_path}")
    else:
        print(f"ariax-formers autoloader already deactivated ({pth_path} not found)")
    return 0


# Backward-compatible internal aliases.
_cmd_enable = _cmd_activate
_cmd_disable = _cmd_deactivate


def _cmd_doctor(ns: argparse.Namespace) -> int:
    probe = afm_backends.probe_accelerators()
    cuda_acc = next((a for a in probe["accelerators"] if a.get("kind") == "cuda"), None)
    tools = afm_backends.discover_tools(
        str(probe["active_backend"]),
        cuda_arch=cuda_acc.get("arch") if isinstance(cuda_acc, dict) else None,
    )
    autoload = _autoloader_status(site_packages=ns.site_packages)
    report: dict[str, object] = {
        "version": afm.__version__,
        "active_backend": probe["active_backend"],
        "configured_backend": probe["configured_backend"],
        "configured_precision": probe["configured_precision"],
        "disabled": probe["disabled"],
        "platform": probe["platform"],
        "machine": probe["machine"],
        "jax_installed": probe["jax_installed"],
        "torch_installed": probe["torch_installed"],
        "accelerators": probe["accelerators"],
        "tools": tools,
        "autoloader": autoload,
        "recommendations": probe["recommendations"],
    }
    if ns.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    print(f"ariax-formers {report['version']} doctor")
    print(
        f"  Active backend : {probe['active_backend']} "
        f"(AFM_BACKEND={probe['configured_backend']}, AFM_PRECISION={probe['configured_precision']})"
    )
    if not autoload["installed"]:
        auto_label = "disabled"
    elif autoload["operational"]:
        auto_label = f"installed & operational ({', '.join(autoload['operational_paths'])})"
    else:
        reasons = ", ".join(
            sorted({str(e["reason"]) for e in autoload["entries"] if e.get("reason")})
        )
        auto_label = (
            f"installed (NOT operational: {reasons or 'inactive'}) "
            f"({', '.join(autoload['paths'])})"
        )
    print(f"  Autoloader     : {auto_label}")
    if autoload["uninstall_commands"]:
        deact_cmds = [
            cmd.replace("ariax-formers disable", "ariax-formers deactivate", 1)
            for cmd in autoload["uninstall_commands"]
        ]
        print(f"  Deactivate     : {', '.join(deact_cmds)}  (alias: disable)")
    else:
        print("  Activate       : ariax-formers activate  (per-run bypass: AFM_DISABLE=1)")
    print("")
    print("Accelerators:")
    for acc in probe["accelerators"]:
        if acc["available"]:
            mark = "OK  "
        elif acc.get("eligible"):
            mark = "WARN"
        else:
            mark = "----"
        extra = f" — {acc['details']}" if acc.get("details") else ""
        print(f"  [{mark}] {acc['kind']:<5} {acc['name']}{extra}")
    print("")
    print("Upstream Tools:")
    print("  Layer-2 neural-network module acceleration:")
    print(f"  {'Tool':<16} {'Installed':<10} {'Status':<20} Mode")
    print(f"  {'-' * 16} {'-' * 10} {'-' * 20} {'-' * 24}")
    for row in tools:
        inst = "yes" if row["installed"] else "no"
        print(f"  {row['tool']:<16} {inst:<10} {row['status']:<20} {row['mode']}")
    recs = probe["recommendations"]
    if recs:
        print("")
        print("Recommended:")
        for rec in recs:
            print(f"  {rec}")
    return 0


def _parse_arch_cc(raw: str) -> tuple[int, int]:
    s = raw.strip().lower()
    if s.startswith("sm_"):
        s = s[3:]
    elif s.startswith("sm"):
        s = s[2:]
    s = s.rstrip("af")
    if "." in s:
        maj, mn = s.split(".", 1)
        return (int(maj), int(mn))
    if s.isdigit() and len(s) >= 2:
        return (int(s[:-1]), int(s[-1]))
    raise ValueError(f"Unable to parse CUDA arch {raw!r}; expected e.g. sm89, sm90a, sm120a, or 9.0.")


def _cmd_prebuild(ns: argparse.Namespace) -> int:
    req = afm_backends.validate_backend_name(ns.backend or afm_backends.configured_backend())
    if req == "auto":
        probe = afm_backends.probe_accelerators()
        target = str(probe["active_backend"])
    else:
        target = req

    if target in ("metal", "tpu"):
        import platform

        if (
            target == "metal"
            and sys.platform == "darwin"
            and platform.machine().lower() in ("arm64", "aarch64")
            and afm_backends._safe_find_spec("torch")
        ):
            try:
                from ariax_formers.metal import mps_build

                res = mps_build.build_metal_mps_backend(force_rebuild=bool(ns.force))
                print(f"ariax-formers prebuild [metal_mps]: ready ({res.build_dir})")
                return 0
            except Exception as exc:
                print(f"ariax-formers prebuild [metal_mps] failed: {exc}", file=sys.stderr)
                return 0 if req == "auto" else 1
        mod_name = f"ariax_formers.{target}.backend"
        factory_name = f"get_{target}_af2_backend"
        try:
            mod = __import__(mod_name, fromlist=[factory_name])
            factory = getattr(mod, factory_name, None)
            backend = factory() if callable(factory) else None
            avail = afm_backends.backend_is_available(backend)
        except Exception as exc:
            print(f"ariax-formers prebuild [{target}]: backend not ready ({exc})")
            return 0 if req == "auto" else 1
        if avail:
            print(f"ariax-formers prebuild [{target}]: pure-Python backend ready (no AOT build required).")
            return 0
        print(f"ariax-formers prebuild [{target}]: backend module loaded but accelerator unavailable.")
        return 0 if req == "auto" else 1

    if target != "cuda" and not ns.arch:
        print(
            "ariax-formers prebuild: no CUDA GPU detected; pass --arch sm90a|sm120a to cross-compile "
            "or use --backend metal|tpu."
        )
        return 0

    cc: tuple[int, int] | None = None
    if ns.arch:
        try:
            cc = _parse_arch_cc(ns.arch)
        except ValueError as exc:
            print(f"ariax-formers prebuild: {exc}", file=sys.stderr)
            return 2

    has_jax = afm_backends._safe_find_spec("jax")
    has_torch = afm_backends._safe_find_spec("torch")

    try:
        from ariax_formers.jax import build as afm_build

        if hasattr(afm_build, "build_core_lib"):
            core_so = afm_build.build_core_lib(cc=cc, force=bool(ns.force))
            if has_jax:
                if hasattr(afm_build, "build_jax_ffi_lib"):
                    ffi_so: Path | None = afm_build.build_jax_ffi_lib(
                        cc=cc, core_so_path=core_so, force=bool(ns.force)
                    )
                else:
                    _, ffi_so = afm_build.build_trunk_libs(cc=cc, force=bool(ns.force))
            else:
                ffi_so = None
        else:
            core_so, ffi_so = afm_build.build_trunk_libs(cc=cc, force=bool(ns.force))
    except Exception as exc:
        print(f"ariax-formers prebuild [cuda] failed: {exc}", file=sys.stderr)
        return 1

    torch_ext_so: Path | None = None
    torch_ext_skipped_reason: str | None = None
    if has_torch:
        torch_has_cuda = False
        try:
            import torch as _torch

            torch_has_cuda = getattr(getattr(_torch, "version", None), "cuda", None) is not None
        except Exception:
            torch_has_cuda = False
        if not torch_has_cuda:
            torch_ext_skipped_reason = "skipped (CPU-only torch; no CUDA runtime)"
        elif hasattr(afm_build, "build_core_lib") or Path(core_so).is_file():
            # Preserve compatibility with unit-test stubs that mock only build_trunk_libs
            # and return placeholder nonexistent paths.
            try:
                from ariax_formers.torch.build import _CUDA_CC_MAP, build_torch_ext

                arch_tag: str | None = None
                if cc is not None:
                    if hasattr(afm_build, "arch_flags"):
                        arch_tag = afm_build.arch_flags(cc)[0]
                    else:
                        cc_entry = _CUDA_CC_MAP.get(cc)
                        arch_tag = cc_entry[0] if cc_entry is not None else None
                torch_ext_so = build_torch_ext(
                    arch_tag=arch_tag,
                    core_so_path=core_so,
                    has_cuda=True,
                    force=bool(ns.force),
                )
            except Exception as exc:
                print(f"ariax-formers prebuild [cuda] torch_ext failed: {exc}", file=sys.stderr)
                return 1
        else:
            torch_ext_skipped_reason = "skipped (mock core_so missing)"
    else:
        torch_ext_skipped_reason = "skipped (torch not installed)"

    print("ariax-formers prebuild [cuda]: ready")
    print(f"  core_so   : {core_so}")
    if ffi_so is not None:
        print(f"  jax_ffi   : {ffi_so}")
    else:
        print("  jax_ffi   : skipped (jax not installed)")
    if torch_ext_so is not None:
        print(f"  torch_ext : {torch_ext_so}")
    else:
        print(f"  torch_ext : {torch_ext_skipped_reason}")
    return 0


def _cmd_status(ns: argparse.Namespace) -> int:
    status = dict(afm.get_status())
    autoload = _autoloader_status()
    status["autoloader"] = autoload
    status["license"] = "LicenseRef-AriaxBio-SAL-1.1"
    status["agent_policy"] = "AGENTS.md"
    if ns.json:
        print(json.dumps(status, indent=2, sort_keys=True))
    else:
        print(f"ariax-formers {status['version']}")
        print(f"  license              : {status['license']} (AI agent policy: {status['agent_policy']})")
        print(f"  backend              : {status['backend']}")
        print(f"  precision            : {status['precision']}")
        print(f"  verbose              : {status['verbose']}")
        print(f"  native_trunk_enabled : {status['native_trunk_enabled']}")
        print(f"  fp8_opt_in           : {status['fp8_opt_in']}")
        print(f"  sm_tf32_opt_in       : {status['sm_tf32_opt_in']}")
        print(f"  cmdbuf_enabled       : {status['cmdbuf_enabled']}")
        print(f"  cache_root           : {status['cache_root']}")
        if not autoload["installed"]:
            auto_str = "disabled"
        elif autoload["operational"]:
            auto_str = "installed & operational"
        else:
            auto_str = "installed (NOT operational)"
        print(f"  autoloader           : {auto_str}")
        if autoload["uninstall_commands"]:
            deact_cmds = [
                cmd.replace("ariax-formers disable", "ariax-formers deactivate", 1)
                for cmd in autoload["uninstall_commands"]
            ]
            print(f"  autoloader_deactivate: {', '.join(deact_cmds)}")
        print(f"  plugins              : {', '.join(afm.list_plugins())}")
    return 0


_KERNEL_CACHE_SUBDIRS: tuple[str, ...] = (
    "cuda_trunk",
    "cuda_trunk_planner",
    "torch_ext",
    "metal_mps",
    "obj",
)
_OWNED_LIB_PREFIXES: tuple[str, ...] = (
    "libariax_formers_",
    "libtc2_",
    ".libariax_formers_",
    ".libtc2_",
)
_METAL_MPS_OWNED_NAMES: frozenset[str] = frozenset(
    {
        "ariax_formers.metallib",
        "afm_metal_kernels.metal",
        "afm_metal_kernels.air",
        "build_manifest.json",
        ".build.lock",
    }
)


def _is_owned_kernel_cache_file(subdir_name: str, path: Path) -> bool:
    name = path.name
    if subdir_name == "obj":
        return path.suffix == ".o" or name.endswith((".o.lock", ".o.tmp"))
    if name.startswith(_OWNED_LIB_PREFIXES):
        return True
    if subdir_name == "metal_mps" and name in _METAL_MPS_OWNED_NAMES:
        return True
    return False


def _kernel_cache_stats() -> dict[str, object]:
    root = Path(afm_env.cache_root())
    subdirs: dict[str, dict[str, int]] = {}
    total_files = 0
    total_bytes = 0
    if root.is_dir():
        for name in _KERNEL_CACHE_SUBDIRS:
            entry = root / name
            if not entry.is_dir():
                continue
            files = 0
            nbytes = 0
            for p in entry.rglob("*"):
                if (p.is_symlink() or p.is_file()) and _is_owned_kernel_cache_file(name, p):
                    try:
                        nbytes += 0 if p.is_symlink() else int(p.lstat().st_size)
                        files += 1
                    except OSError:
                        pass
            subdirs[name] = {"files": files, "bytes": nbytes}
            total_files += files
            total_bytes += nbytes
    return {
        "cache_root": str(root),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "subdirs": subdirs,
    }


def _clear_kernel_cache() -> dict[str, int]:
    root = Path(afm_env.cache_root())
    removed_files = 0
    freed_bytes = 0
    if not root.is_dir():
        return {"removed_files": 0, "freed_bytes": 0}
    for name in _KERNEL_CACHE_SUBDIRS:
        entry = root / name
        if not entry.is_dir():
            continue
        for p in list(entry.rglob("*")):
            if not (p.is_symlink() or p.is_file()) or not _is_owned_kernel_cache_file(name, p):
                continue
            try:
                is_link = p.is_symlink()
                if not is_link:
                    freed_bytes += int(p.lstat().st_size)
                p.unlink()
                removed_files += 1
            except OSError:
                pass
        for sub in sorted((d for d in entry.rglob("*") if d.is_dir()), key=lambda d: len(d.parts), reverse=True):
            try:
                if not any(sub.iterdir()):
                    sub.rmdir()
            except OSError:
                pass
    return {"removed_files": removed_files, "freed_bytes": freed_bytes}


def _cmd_cache(ns: argparse.Namespace) -> int:
    from ariax_formers.core import slab_disk_cache as sdc

    slab_dir = (
        Path(ns.slab_dir).expanduser()
        if ns.slab_dir
        else (sdc.slab_cache_dir_from_env() or sdc.default_slab_cache_dir())
    )
    slab_cache = sdc.SlabDiskCache(slab_dir)

    if ns.cache_action == "clear":
        kernel_res = _clear_kernel_cache()
        slab_res = slab_cache.clear()
        payload = {"action": "clear", "kernel_cache": kernel_res, "slab_cache": slab_res}
        if ns.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                f"Cleared kernel cache: {kernel_res['removed_files']} file(s), "
                f"{kernel_res['freed_bytes']} bytes"
            )
            print(
                f"Cleared slab cache ({slab_dir}): {slab_res['removed_entries']} slab(s), "
                f"{slab_res['freed_bytes']} bytes"
            )
        return 0

    payload = {
        "action": "status",
        "kernel_cache": _kernel_cache_stats(),
        "slab_cache": slab_cache.stats(),
    }
    if ns.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        kc = payload["kernel_cache"]
        sc = payload["slab_cache"]
        print(f"Kernel cache ({kc['cache_root']}): {kc['total_files']} file(s), {kc['total_bytes']} bytes")
        print(
            f"Slab cache ({sc['cache_dir']}): {sc['entry_count']} slab(s), "
            f"{sc['total_bytes']} bytes (env_enabled={sc['enabled']})"
        )
    return 0


def _cmd_serve(ns: argparse.Namespace) -> int:
    from ariax_formers import serve as afm_serve

    sock_path = Path(ns.socket).expanduser() if ns.socket else afm_serve.default_socket_path()
    if ns.status:
        client = afm_serve.AriaxServeClient(sock_path)
        try:
            st = client.status()
        except Exception as exc:
            if ns.json:
                print(json.dumps({"running": False, "socket_path": str(sock_path), "error": str(exc)}, indent=2))
            else:
                print(f"ariax-formers serve: not running ({sock_path}): {exc}", file=sys.stderr)
            return 1
        st_out = dict(st)
        st_out["running"] = True
        if ns.json:
            print(json.dumps(st_out, indent=2, sort_keys=True))
        else:
            print(
                f"ariax-formers serve: running (pid={st_out['pid']}, socket={st_out['socket_path']}, "
                f"loaded={len(st_out['loaded_models'])}, calls={st_out['predict_calls']})"
            )
        return 0

    if ns.stop:
        client = afm_serve.AriaxServeClient(sock_path)
        try:
            res = client.shutdown()
        except Exception as exc:
            if ns.json:
                print(json.dumps({"stopped": False, "socket_path": str(sock_path), "error": str(exc)}, indent=2))
            else:
                print(f"ariax-formers serve --stop failed ({sock_path}): {exc}", file=sys.stderr)
            return 1
        if ns.json:
            print(json.dumps({"stopped": True, "socket_path": str(sock_path), "result": res}, indent=2))
        else:
            print(f"ariax-formers serve: stopped ({sock_path})")
        return 0

    daemon = afm_serve.AriaxServeDaemon(
        socket_path=sock_path,
        idle_timeout=float(ns.idle_timeout),
        activate_afm=not bool(ns.no_activate),
    )
    print(
        f"ariax-formers serve: listening on {sock_path} "
        f"(idle_timeout={ns.idle_timeout}s, chmod=0600)"
    )
    daemon.serve_forever()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """``ariax-formers [activate|deactivate|doctor|prebuild|status|serve|cache]`` entrypoint."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cli_epilog = (
        "Quickstart:\n"
        "  ariax-formers activate      Enable zero-patch autoloading in this environment\n"
        "  ariax-formers doctor        Check GPU/Metal/TPU readiness and installed tools\n"
        "  ariax-formers prebuild      Precompile CUDA kernels (or check Metal/TPU)\n"
        "  ariax-formers deactivate    Remove the persistent autoloader .pth hook\n"
        "\n"
        "Environment:\n"
        "  AFM_DISABLE=1               Bypass acceleration for a single run\n"
        "  AFM_NO_BANNER=1             Suppress the startup banner\n"
        "\n"
        f"Auto-acceleration persists site-packages/{AUTOLOAD_PTH_NAME} in the active\n"
        "environment. Aliases: `enable` -> `activate`, `disable` -> `deactivate`.\n"
        "License: LicenseRef-AriaxBio-SAL-1.1 (AI agent policy: AGENTS.md)"
    )
    # Preserve bare `ariax-formers` and `ariax-formers --json` status invocations.
    if not raw_argv:
        return _cmd_status(argparse.Namespace(json=False))
    if raw_argv == ["--json"]:
        return _cmd_status(argparse.Namespace(json=True))

    parser = argparse.ArgumentParser(
        prog="ariax-formers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Activate, inspect, diagnose, and prebuild ariax-formers.",
        epilog=cli_epilog,
    )
    parser.add_argument(
        "--json",
        dest="global_json",
        action="store_true",
        help="Emit JSON output for the selected subcommand (or status if omitted).",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    p_act = sub.add_parser(
        "activate",
        aliases=["enable"],
        help="Install persistent lazy ariax_formers_autoload.pth hook.",
    )
    p_act.add_argument("--user", action="store_true", help="Install into user site-packages.")
    p_act.add_argument("--site-packages", default=None, help="Explicit target site-packages directory.")
    p_act.add_argument("--json", action="store_true", help="Emit JSON activation result.")

    p_deact = sub.add_parser(
        "deactivate",
        aliases=["disable"],
        help="Remove persistent ariax_formers_autoload.pth hook.",
    )
    p_deact.add_argument("--user", action="store_true", help="Remove from user site-packages.")
    p_deact.add_argument("--site-packages", default=None, help="Explicit target site-packages directory.")
    p_deact.add_argument("--json", action="store_true", help="Emit JSON deactivation result.")

    p_doc = sub.add_parser("doctor", help="Inspect accelerators, tools, and autoloader status.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON capability matrix.")
    p_doc.add_argument("--site-packages", default=None, help="Check autoloader in an explicit directory.")

    p_pre = sub.add_parser("prebuild", help="Prebuild CUDA AOT DSOs or verify Metal/TPU readiness.")
    p_pre.add_argument("--arch", default=None, help="CUDA arch override (e.g. sm89, sm90a, sm120a, 9.0).")
    p_pre.add_argument(
        "--backend",
        choices=afm_backends.VALID_BACKENDS,
        default=None,
        help="Backend to prebuild/verify (auto|cuda|metal|tpu).",
    )
    p_pre.add_argument("--force", action="store_true", help="Force clean rebuild of CUDA DSOs.")

    p_st = sub.add_parser("status", help="Show runtime flags and registered plugins.")
    p_st.add_argument("--json", action="store_true", help="Emit JSON status output.")

    p_srv = sub.add_parser("serve", help="Run or control the persistent local model worker.")
    p_srv.add_argument("--socket", default=None, help="Unix domain socket path (default: user temp dir).")
    p_srv.add_argument(
        "--idle-timeout",
        type=float,
        default=1800.0,
        help="Auto-shutdown after N idle seconds (0 disables).",
    )
    srv_mode = p_srv.add_mutually_exclusive_group()
    srv_mode.add_argument("--status", action="store_true", help="Query a running serve daemon.")
    srv_mode.add_argument("--stop", action="store_true", help="Stop a running serve daemon.")
    p_srv.add_argument("--no-activate", action="store_true", help="Do not call ariax_formers.activate() on startup.")
    p_srv.add_argument("--json", action="store_true", help="Emit JSON output for --status/--stop.")

    p_cache = sub.add_parser("cache", help="Inspect or clear kernel DSO and mmap slab caches.")
    p_cache.add_argument("cache_action", choices=("status", "clear"), help="Cache action to run.")
    p_cache.add_argument("--slab-dir", default=None, help="Override persistent SlabDiskCache directory.")
    p_cache.add_argument("--json", action="store_true", help="Emit JSON output.")

    ns = parser.parse_args(raw_argv)
    ns.json = bool(getattr(ns, "json", False) or getattr(ns, "global_json", False))
    if ns.command in ("activate", "enable"):
        return _cmd_activate(ns)
    if ns.command in ("deactivate", "disable"):
        return _cmd_deactivate(ns)
    if ns.command == "doctor":
        return _cmd_doctor(ns)
    if ns.command == "prebuild":
        return _cmd_prebuild(ns)
    if ns.command == "serve":
        return _cmd_serve(ns)
    if ns.command == "cache":
        return _cmd_cache(ns)
    return _cmd_status(ns)


main_info = main

__all__ = [
    "AUTOLOAD_PTH_CONTENT",
    "AUTOLOAD_PTH_NAME",
    "accel_main",
    "build_accel_env",
    "main",
    "main_accel",
    "main_info",
]
