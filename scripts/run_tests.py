#!/usr/bin/env python3
"""Minimal zero-dependency test runner (uses pytest if installed, else runs test_* directly)."""

from __future__ import annotations

import importlib.util
import inspect
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _install_pytest_shim() -> None:
    if "pytest" in sys.modules:
        return
    try:
        import pytest  # noqa: F401
        return
    except ImportError:
        pass

    mod = types.ModuleType("pytest")

    class _Mark:
        @staticmethod
        def parametrize(argnames: str, argvalues, ids=None):
            names = [a.strip() for a in argnames.split(",")]

            def _dec(fn):
                fn._param_names = names
                fn._param_values = list(argvalues)
                return fn

            return _dec

    mod.mark = _Mark()
    sys.modules["pytest"] = mod


def main(paths: list[str]) -> int:
    target_paths = paths or ["tests/unit", "tests/checker", "tests/codegen", "tests/formal"]
    try:
        import pytest  # type: ignore

        return int(pytest.main(["-v", *target_paths]))
    except ImportError:
        pass

    _install_pytest_shim()
    files: list[Path] = []
    for p in target_paths:
        path = ROOT / p
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("test_*.py")))

    passed = 0
    failed = 0
    t0 = time.perf_counter()

    for fp in files:
        spec = importlib.util.spec_from_file_location(fp.stem, fp)
        assert spec and spec.loader
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        for name, obj in inspect.getmembers(m, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            if hasattr(obj, "_param_values"):
                for i, vals in enumerate(obj._param_values):
                    case_id = vals[0] if isinstance(vals, tuple) and vals and isinstance(vals[0], str) else str(i)
                    try:
                        if isinstance(vals, tuple):
                            obj(*vals)
                        else:
                            obj(vals)
                        print(f"PASS {fp.relative_to(ROOT)}::{name}[{case_id}]")
                        passed += 1
                    except Exception as exc:
                        print(f"FAIL {fp.relative_to(ROOT)}::{name}[{case_id}]: {exc}")
                        failed += 1
            else:
                try:
                    obj()
                    print(f"PASS {fp.relative_to(ROOT)}::{name}")
                    passed += 1
                except Exception as exc:
                    print(f"FAIL {fp.relative_to(ROOT)}::{name}: {exc}")
                    failed += 1

    dt = time.perf_counter() - t0
    print(f"\nSummary: {passed} passed, {failed} failed in {dt:.3f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
