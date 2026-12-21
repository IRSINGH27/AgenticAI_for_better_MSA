#!/usr/bin/env python3
"""One-shot migration: the repository's code by technical layer.

Moves (with git mv, so the history follows):
    scripts/<mod>            -> src/agent_a/<layer>/<mod>
    agent_b/scripts/<mod>    -> src/agent_b/<layer>/<mod>
    benchmark/<mod>          -> src/benchmark/<mod>
    (the repo-level tools)    -> src/ops/<mod>

and rewrites the imports to absolute dotted paths.  Run from the repo root:

    python tools/migrate_layers.py --moves
    python tools/migrate_layers.py --imports
"""
import argparse
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

# module -> layer, for agent A
A = {
    "config": "core", "metrics": "core", "extended_metrics": "core",
    "feature_extract": "core", "convergence": "core", "logger": "core",
    "extra_args": "core", "format_tools": "core", "mafft_config": "core",
    "ai_controller": "llm", "llm_core": "llm",
    "rag_retrieve": "memory", "rag_store": "memory", "rag_context": "memory",
    "rag_advanced": "memory", "knowledge_base": "memory", "embeddings": "memory",
    "tfidf_sparse": "memory", "toon_format": "memory",
    "msa_runner": "align", "muscle_runner": "align", "esm_aligner": "align",
    "esm_analysis": "align", "trimal_runner": "align", "tree_runner": "align",
    "pipeline_loop": "runtime", "learned_policy": "runtime",
    "build_knowledge": "build", "clean_kb": "build", "pfamSep": "build",
    "dashboard": "report", "visualization": "report",
    "feedback_system": "report", "export_import": "report",
    "protein_embeddings": "shared", "agent_a_shared": "shared",
    "workspace": "shared",
    "test_pipeline": "tests",
    "make_pfam_testset": "ops", "run_pfam_testset": "ops",
    "report_pfam_testset": "ops", "gen_workspace_rules": "ops",
}
# module -> layer, for agent B
B = {
    "config": "core", "env": "core", "features": "core", "tree_eval": "core",
    "trimmers": "core", "trees": "core", "simulate": "core", "stats": "core",
    "splits": "core",
    "decide": "runtime", "rag": "runtime", "llm_client": "runtime",
    "memory": "runtime", "esm_trimmer": "runtime",
    "build_training_trees": "training", "label_dataset": "training",
    "train": "training", "thresholds": "training", "relabel": "training",
    "tune_composite": "training",
    "evaluate_holdout": "evaluation", "report": "evaluation",
    "proxy_features": "evaluation", "proxy_eval": "evaluation",
    "phase1_validate": "evaluation", "verify_tools": "evaluation",
    "run_workflow": "cli",
}
OPS = {"make_pfam_testset", "run_pfam_testset", "report_pfam_testset",
       "gen_workspace_rules"}
SHARED_FROM_B = {"agent_a_shared"}

LAYERS_A = ["core", "llm", "memory", "align", "runtime", "build", "report",
             "tests", "shared"]
LAYERS_B = ["core", "runtime", "training", "evaluation", "cli", "tests"]


SHARED = {"protein_embeddings", "agent_a_shared", "workspace"}


def dotted_a(mod):
    if mod in SHARED:
        return f"shared.{mod}"
    return f"agent_a.{A[mod]}.{mod}"


def dotted_b(mod):
    return f"agent_b.{B[mod]}.{mod}"


def do_moves():
    for layer in LAYERS_A + LAYERS_B + ["benchmark", "ops"]:
        d = REPO / "src" / layer if layer in ("benchmark", "ops") else \
            REPO / "src" / ("agent_a" if layer in LAYERS_A else "agent_b") / layer
        d.mkdir(parents=True, exist_ok=True)
        init = d / "__init__.py"
        if not init.exists():
            init.write_text("")
    # the package roots
    for pkg in ("agent_a", "agent_b"):
        (REPO / "src" / pkg / "__init__.py").touch()
    moved = 0
    for src_dir, table, pkg in (("scripts", A, "agent_a"),
                                ("agent_b/scripts", B, "agent_b")):
        base = REPO / src_dir
        for path in sorted(base.glob("*.py")):
            mod = path.stem
            if mod not in table:
                continue
            if mod == "__init__":
                continue
            if mod in SHARED_FROM_B:
                dest = REPO / "src" / "shared" / mod
            elif mod in OPS:
                dest = REPO / "src" / "ops" / mod
            else:
                dest = REPO / "src" / pkg / table[mod] / mod
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "mv", str(path), str(dest)], check=True,
                           cwd=REPO)
            moved += 1
    # the benchmark harness
    base = REPO / "benchmark"
    for path in sorted(base.glob("*.py")):
        dest = REPO / "src" / "benchmark" / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", str(path), str(dest)], check=True, cwd=REPO)
        moved += 1
    print(f"moved {moved} files")


def rewrite(path: pathlib.Path):
    text = original = path.read_text(errors="replace")

    # 1. from agent_b.scripts.X import ...   ->  from agent_b.<layer>.X import ...
    def sub_b_mod(m):
        indent, mod = m.group(1), m.group(2)
        if mod not in B:
            return m.group(0)
        return f"{indent}from {dotted_b(mod)} import"
    text = re.sub(r"^(\s*)from agent_b\.scripts\.(\w+) import", sub_b_mod, text,
                  flags=re.M)

    # 2. from agent_b.scripts import a, b as c, d   ->  split by layer
    def sub_b_pkg(m):
        indent = m.group(1)
        names = [n.strip() for n in m.group(2).split(",")]
        out = []
        for name in names:
            base = name.split(" as ")[0].strip()
            if base not in B:
                continue
            alias = f" as {name.split(' as ')[1].strip()}" if " as " in name else ""
            out.append(f"{indent}from {dotted_b(base)} import {base}{alias}")
        return "\n".join(out)
    text = re.sub(r"^(\s*)from agent_b\.scripts import (.+)$", sub_b_pkg, text,
                  flags=re.M)

    # 3. from . import a, b     (inside agent_b)  ->  absolute, split by layer
    def sub_rel_pkg(m):
        indent = m.group(1)
        names = [n.strip() for n in m.group(2).split(",")]
        out = []
        for name in names:
            base = name.split(" as ")[0].strip()
            if base not in B:
                continue
            alias = f" as {name.split(' as ')[1].strip()}" if " as " in name else ""
            out.append(f"{indent}from {dotted_b(base)} import {base}{alias}")
        return "\n".join(out)
    text = re.sub(r"^(\s*)from \. import (.+)$", sub_rel_pkg, text, flags=re.M)

    # 4. from .X import ...      ->  absolute
    def sub_rel_mod(m):
        indent, mod = m.group(1), m.group(2)
        if mod in B:
            return f"{indent}from {dotted_b(mod)} import"
        if mod in A:
            return f"{indent}from {dotted_a(mod)} import"
        return m.group(0)
    text = re.sub(r"^(\s*)from \.(\w+) import", sub_rel_mod, text, flags=re.M)

    # 5. the flat agent-A imports: from X import ...
    def sub_flat(m):
        indent, mod = m.group(1), m.group(2)
        if mod in A:
            return f"{indent}from {dotted_a(mod)} import"
        if mod in B:
            return f"{indent}from {dotted_b(mod)} import"
        return m.group(0)
    text = re.sub(r"^(\s*)from (\w+) import", sub_flat, text, flags=re.M)

    if text != original:
        path.write_text(text)
        return True
    return False


def do_imports():
    changed = 0
    for path in sorted((REPO / "src").rglob("*.py")):
        if rewrite(path):
            changed += 1
    print(f"rewrote the imports in {changed} files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", action="store_true")
    ap.add_argument("--imports", action="store_true")
    args = ap.parse_args()
    if args.moves:
        do_moves()
    if args.imports:
        do_imports()
