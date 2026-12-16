#!/usr/bin/env python3
"""Every name a program test imports from a sibling module exists.

    program_import_test.py

The program tests that need a model are gated on a CMake variable, so a helper they import can be removed or renamed
and no hosted job notices: the import fails only when someone configures that model. This reads the sibling imports
without running them, so it needs no engine, no model and no GPU.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def top_level_names(path: Path) -> set[str]:
    """The names a module defines (or imports) at its top level."""
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
    return names


def main() -> int:
    modules = {p.stem: p for p in HERE.glob("*.py")}
    defined = {name: top_level_names(path) for name, path in modules.items()}
    failures = 0
    for path in sorted(modules.values()):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if not isinstance(node, ast.ImportFrom) or node.level or node.module not in modules:
                continue
            for alias in node.names:
                if alias.name != "*" and alias.name not in defined[node.module]:
                    print(f"FAIL {path.name}: from {node.module} import {alias.name}: not defined")
                    failures += 1
    if failures:
        print(f"{failures} unresolved sibling import(s)")
        return 1
    print(f"{len(modules)} modules, sibling imports resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
