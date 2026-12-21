#!/usr/bin/env python3
"""Second half of the layer migration: the paths.

The repo root used to sit one level above the package directory; it now sits
three levels below a module inside src/<pkg>/<layer>/.  Every file that
resolved a path from __file__ has to grow one level, and every sys.path hack
has to point at src/ instead of the old package directory.

Run from the repo root:
    python tools/migrate_layers.py --paths
"""
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
SRC = REPO / "src"


def patch(path: pathlib.Path, pairs):
    text = original = path.read_text(errors="replace")
    for old, new in pairs:
        text = text.replace(old, new)
    if text != original:
        path.write_text(text)
        return True
    return False


def main() -> int:
    changed = []

    # ---- agent A: the repo root is three levels up from a module
    for path in sorted((SRC / "agent_a").rglob("*.py")):
        if patch(path, [
            ("SCRIPT_DIR.parent /", "SCRIPT_DIR.parents[2] /"),
            ("SCRIPT_DIR.parent\n", "SCRIPT_DIR.parents[2]\n"),
            ("pathlib.Path(__file__).resolve().parent.parent",
             "pathlib.Path(__file__).resolve().parents[2]"),
            ("pathlib.Path(__file__).parent.parent",
             "pathlib.Path(__file__).parents[2]"),
        ]):
            changed.append(path)

    # ---- the shared layer (src/shared/<mod>.py): the root is two levels up
    for path in sorted((SRC / "shared").rglob("*.py")):
        if patch(path, [
            ("SCRIPT_DIR.parent /", "SCRIPT_DIR.parents[2] /"),
            ("SCRIPT_DIR.parent\n", "SCRIPT_DIR.parents[2]\n"),
            ("pathlib.Path(__file__).resolve().parent.parent",
             "pathlib.Path(__file__).resolve().parents[2]"),
            ("pathlib.Path(__file__).parent.parent",
             "pathlib.Path(__file__).parents[2]"),
        ]):
            changed.append(path)

    # ---- agent B: the root is three levels up, and the path hacks point at src
    for path in sorted((SRC / "agent_b").rglob("*.py")):
        if patch(path, [
            ("HERE.parent.parent", "HERE.parents[2]"),
            ("pathlib.Path(__file__).resolve().parents[2]",
             "pathlib.Path(__file__).resolve().parents[3]"),
            ("sys.path.insert(0, str(HERE.parents[2]))",
             "sys.path.insert(0, str(HERE.parents[2]))"),
            ("sys.path.insert(0, str(ROOT))", "sys.path.insert(0, str(ROOT))"),
        ]):
            changed.append(path)

    # ---- the ops tools and the benchmark harness
    for path in sorted(list((SRC / "ops").rglob("*.py")) +
                       list((SRC / "benchmark").rglob("*.py"))):
        if patch(path, [
            ("HERE.parent.parent", "HERE.parents[2]"),
            ("pathlib.Path(__file__).resolve().parent.parent",
             "pathlib.Path(__file__).resolve().parents[2]"),
            ("str(REPO / \"scripts\")", "str(REPO / \"src\")"),
            ("sys.path.insert(0, str(HERE))", "sys.path.insert(0, str(HERE))"),
        ]):
            changed.append(path)

    print(f"patched {len(changed)} files")
    for p in changed[:10]:
        print(f"   {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
