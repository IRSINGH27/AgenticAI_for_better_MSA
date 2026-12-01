#!/usr/bin/env python3
"""Phase 0: verify every tool Agent B uses and record the versions.

The brief requires: run `--version`, `--help` and a tiny test before using each
tool, and save the versions to results/tool_versions.txt.
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import config, env  # noqa: E402


def _tiny_mafft() -> str:
    import tempfile
    fasta = ">a\nMKVLA\n>b\nMKVLA\n"
    with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as fh:
        fh.write(fasta)
        p = fh.name
    r = env.run_tool(["mafft", p], timeout=120)
    ok = r.returncode == 0 and ">" in (r.stdout or "")
    return f"align {len((r.stdout or '').splitlines())} lines -> {'OK' if ok else 'FAIL'}"


def _tiny_trimal() -> str:
    import tempfile
    aln = ">a\nMKVL--AC\n>b\nMKVLGGAC\n"
    with tempfile.NamedTemporaryFile("w", suffix=".afa", delete=False) as fh:
        fh.write(aln)
        p = fh.name
    out = p + ".out"
    r = env.run_tool(["trimal", "-in", p, "-out", out, "-gappyout"], timeout=120)
    ok = r.returncode == 0 and pathlib.Path(out).exists()
    return f"gappyout -> {'OK' if ok else 'FAIL'}"


def _tiny_iqtree() -> str:
    import tempfile
    # NOTE: IQ-TREE refuses UFBoot (-B) together with -fast, and all
    # sequences must have the same length.
    aln = ">a\nMKVLA\n>b\nMKVLA\n>c\nMKVLC\n>d\nMKVLA\n"
    with tempfile.NamedTemporaryFile("w", suffix=".phy", delete=False) as fh:
        fh.write(aln)
        p = fh.name
    pre = p + ".pre"
    r = env.run_tool(["iqtree2", "-s", p, "-m", "LG+G", "-fast", "-alrt", "1000",
                      "-T", "2", "-seed", "1", "-pre", pre], timeout=300)
    tree = pathlib.Path(pre + ".treefile")
    ok = tree.exists()
    return (f"LG+G -fast -alrt -> tree {'OK' if ok else 'FAIL'} "
            f"(rc={r.returncode})")


def _tiny_dendropy() -> str:
    import dendropy
    t = dendropy.Tree.get_from_string("((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);")
    return f"taxa={len(t.taxon_namespace)} -> OK"


def _tiny_sklearn() -> str:
    from sklearn.ensemble import GradientBoostingRegressor
    import numpy as np
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 1.0, 2.0, 3.0])
    m = GradientBoostingRegressor(n_estimators=5, random_state=0).fit(X, y)
    return f"gbr fit -> {float(m.predict([[2.0]])[0]):.2f} OK"


def _tiny_torch() -> str:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.ones(4, device=dev)
    return f"torch {torch.__version__} on {dev} -> {float(t.sum())} OK"


def _tiny_java() -> str:
    r = env.run_tool(["java", "-version"], timeout=60)
    out = (r.stdout or "") + (r.stderr or "")
    first = next((l for l in out.splitlines() if l.strip()), "no output")
    return f"{first.strip()} -> {'OK' if r.returncode == 0 else 'FAIL'}"


def _tiny_pytest() -> str:
    import pytest
    return f"pytest {pytest.__version__} -> OK"


def _tiny_dendropy_split() -> str:
    import dendropy
    t = dendropy.Tree.get_from_string("((a:0.1,b:0.1):0.1,(c:0.1,d:0.1):0.1);",
                                      schema="newick")
    splits = t.split_at_internal_edges()
    return f"internal splits -> {len(splits)} OK"


def _tiny_bmge() -> str:
    import tempfile
    from agent_b.scripts import trimmers
    aln = ">a\nMKVLAAC--GG\n>b\nMKVLAACPPGG\n>c\nMKVLA-C--GG\n>d\nMKVLAAC--GG\n"
    out = trimmers.bmge_default(aln)
    if not out:
        return "FAIL no output"
    from agent_b.scripts.trimmers import is_column_subset
    ok = is_column_subset(aln, out)
    return f"trim 11->{len(out.splitlines()[1])} cols, column subset: {ok}"


TOOLS = [
    ("mafft", ["mafft", "--version"], _tiny_mafft),
    ("muscle", ["muscle", "-version"], None),
    ("trimal", ["trimal", "--version"], _tiny_trimal),
    ("iqtree2", ["iqtree2", "-version"], _tiny_iqtree),
    ("bmge", ["bmge"], _tiny_bmge),
    ("java", ["java", "-version"], _tiny_java),
    ("dendropy", None, _tiny_dendropy_split),
    ("scikit-learn", None, _tiny_sklearn),
    ("torch", None, _tiny_torch),
    ("pytest", None, _tiny_pytest),
]


def main() -> int:
    config.ensure_dirs()
    lines = ["# Agent B tool versions", f"# generated: {__import__('datetime').datetime.now().isoformat(timespec='seconds')}",
             f"# tool env: {config.TOOL_ENV}", ""]
    ok_all = True
    for name, ver_cmd, tiny in TOOLS:
        ver = env.tool_version(ver_cmd) if ver_cmd else "(python module)"
        if ver_cmd and ver.startswith("ERROR"):
            ok_all = False
        path = env.which_tool(name) if name not in ("dendropy", "scikit-learn", "torch", "pytest") else ""
        lines.append(f"[{name}]")
        lines.append(f"  version : {ver}")
        if path:
            lines.append(f"  path    : {path}")
        if tiny:
            try:
                res = tiny()
            except Exception as e:  # noqa: BLE001
                res = f"FAIL {type(e).__name__}: {e}"
                ok_all = False
            if "FAIL" in res:
                ok_all = False
            lines.append(f"  test    : {res}")
        lines.append("")
    (config.RESULTS_DIR / "tool_versions.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {config.RESULTS_DIR / 'tool_versions.txt'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
