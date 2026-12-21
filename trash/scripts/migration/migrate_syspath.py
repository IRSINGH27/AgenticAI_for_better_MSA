#!/usr/bin/env python3
"""Third part of the layer migration: the sys.path bootstrapping.

Every module now lives in a package under src/, so the path that has to be on
sys.path is src/ (not the old package directory).  This rewrites the hacks
accordingly.

Run from the repo root:
    python tools/migrate_syspath.py
"""
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
SRC = REPO / "src"


def rewrite(path: pathlib.Path, pairs):
    text = original = path.read_text(errors="replace")
    for old, new in pairs:
        text = text.replace(old, new)
    if text != original:
        path.write_text(text)
        return True
    return False


def main() -> int:
    changed = 0

    # ---- agent B: HERE is src/agent_b/<layer> -> src is HERE.parents[1]
    for path in sorted((SRC / "agent_b").rglob("*.py")):
        if rewrite(path, [
            ("sys.path.insert(0, str(HERE.parents[2]))",
             "sys.path.insert(0, str(HERE.parents[1]))"),
            ("sys.path.insert(0, str(ROOT))",
             "sys.path.insert(0, str(ROOT / 'src'))"),
            ("sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))",
             "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))"),
        ]):
            changed += 1

    # ---- agent A: a module is src/agent_a/<layer>/x.py -> src is parents[2]
    for path in sorted((SRC / "agent_a").rglob("*.py")):
        if rewrite(path, [
            ("sys.path.insert(0, str(SCRIPT_DIR))",
             "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))"),
            ("sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve()))",
             "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))"),
        ]):
            changed += 1

    # ---- the shared layer: src/shared/x.py -> src is parents[1]
    for path in sorted((SRC / "shared").rglob("*.py")):
        if rewrite(path, [
            ("sys.path.insert(0, str(SCRIPTS))",
             "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))"),
        ]):
            changed += 1

    # ---- the ops tools: src/ops/x.py -> src is HERE.parents[0]
    for path in sorted((SRC / "ops").rglob("*.py")):
        if rewrite(path, [
            ("sys.path.insert(0, str(HERE))",
             "sys.path.insert(0, str(HERE.parent))"),
        ]):
            changed += 1

    # ---- the benchmark harness: src/benchmark/x.py -> src is HERE.parent
    for path in sorted((SRC / "benchmark").rglob("*.py")):
        if rewrite(path, [
            ("sys.path.insert(0, str(SCRIPTS))",
             "sys.path.insert(0, str(HERE.parent))"),
            ("sys.path.insert(0, str(ROOT / \"scripts\"))",
             "sys.path.insert(0, str(ROOT / \"src\"))"),
            ("sys.path.insert(0, str(HERE.parent / \"scripts\"))",
             "sys.path.insert(0, str(HERE.parent))"),
        ]):
            changed += 1

    print(f"patched the sys.path hacks in {changed} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
