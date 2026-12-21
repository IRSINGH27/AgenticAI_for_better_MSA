"""Agent B must not import Agent A's decision layer.

Since the layer migration the boundary is a PACKAGE boundary: Agent B may
import the shared utility layer (`shared.agent_a_shared`) and nothing else
from Agent A.  Forbidden: every `agent_a.*` module - the decision layer
(learned_policy, pipeline_loop, ai_controller, llm_core), the memory layer
(rag_retrieve) and the build layer - and reading knowledge/bali_policy.json.
"""
import pathlib
import re

AGENT_B_DIR = pathlib.Path(__file__).resolve().parents[1]
PROJECT_ROOT = AGENT_B_DIR.parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"

# the whole of Agent A is off limits, layer by layer
FORBIDDEN_PACKAGES = ("agent_a",)
# the brief: "Read REVIEW_BRIEF.md, HANDOFF.md, benchmark/sp_tc.py and
# benchmark/dataset_roles.py first and reuse their conventions" -> sp_tc is an
# explicitly shared utility (the SP/TC scorer), not a decision module.
ALLOWED_DIRECT = ("protein_embeddings", "extended_metrics", "feature_extract",
                   "sp_tc")


def _agent_b_sources():
    """Every module of Agent B (its layers), the tests excluded."""
    for p in sorted(AGENT_B_DIR.rglob("*.py")):
        if "tests" in p.parts:
            continue
        yield p


def test_no_forbidden_imports():
    offenders = []
    for path in _agent_b_sources():
        text = path.read_text()
        for pkg in FORBIDDEN_PACKAGES:
            if re.search(rf"^\s*(from|import)\s+{pkg}\b", text, re.M):
                offenders.append(f"{path.name} imports {pkg}")
    assert not offenders, "Agent B must not import Agent A: " + \
        "; ".join(offenders)


def test_only_allowlisted_direct_imports():
    """Cross-package imports are only allowed for the shared utility layer."""
    offenders = []
    stdlib = ("os", "sys", "json", "math", "re", "random", "pathlib",
              "tempfile", "subprocess", "requests", "collections",
              "datetime", "statistics", "itertools", "functools",
              "typing", "__future__", "shutil", "glob", "numpy",
              "dendropy", "sklearn", "joblib", "concurrent", "signal",
              "ast", "gzip", "zlib", "csv", "io", "copy", "string",
              "textwrap", "warnings")
    for path in _agent_b_sources():
        for m in re.finditer(r"^\s*from\s+([a-z_][a-z_0-9]*(?:\.[a-z_]+)*)\s+import",
                             path.read_text(), re.M):
            mod = m.group(1)
            top = mod.split(".")[0]
            if top in ("agent_b", "shared", "benchmark"):
                continue
            if top in stdlib:
                continue
            if top in ("torch", "transformers", "numpy", "sklearn",
                       "joblib", "dendropy", "requests", "scipy", "pandas"):
                continue
            offenders.append(f"{path.name}: {mod}")
    assert not offenders, f"unexpected imports: {offenders}"


def test_decide_does_not_import_tree_eval():
    """decide() must never reach the tree evaluator (label mode)."""
    text = (AGENT_B_DIR / "runtime" / "decide.py").read_text()
    assert "tree_eval" not in text, "decide.py must not import tree_eval"


def test_decide_signature_has_no_tree_argument():
    text = (AGENT_B_DIR / "runtime" / "decide.py").read_text()
    sig = re.search(r"def decide\((.*?)\)\s*->", text, re.S)
    assert sig, "decide() not found"
    assert "tree" not in sig.group(1).lower(), \
        f"decide() must not take a tree argument: {sig.group(1)}"


def _code_strings(path):
    """String literals that are NOT docstrings (documentation may mention it)."""
    import ast
    tree = ast.parse(path.read_text())
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                docstrings.add(doc)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in docstrings:
                continue
            out.append(node.value)
    return out


AGENT_A_RAG_FILES = ("esm_gap_stats", "esm_post_stats", "strategy_stats",
                     "type_stats", "tfidf_index", "experiments.jsonl",
                     "processed_families")


def test_agent_a_rag_is_never_read():
    """Agent B has its own RAG store; it must not touch Agent A's."""
    offenders = []
    for path in _agent_b_sources():
        for lit in _code_strings(path):
            for token in AGENT_A_RAG_FILES:
                if token in lit:
                    offenders.append(f"{path.name}: {lit!r}")
    assert not offenders, \
        f"Agent B must not read Agent A's RAG/KB files: {offenders}"
    print("  ✓ Agent B never references Agent A's RAG/KB files")


def test_agent_b_has_its_own_rag_store():
    from agent_b.runtime import rag
    assert rag.store_path().parent != config_path_of_agent_a_kb(), \
        "Agent B's RAG store must live outside Agent A's knowledge dir"
    print("  ✓ Agent B's RAG store is its own")


def config_path_of_agent_a_kb():
    from agent_b.core import config
    return config.PROJECT_ROOT / "knowledge"


def test_agent_a_policy_file_not_read():
    for path in _agent_b_sources():
        for lit in _code_strings(path):
            assert "bali_policy" not in lit, \
                f"{path.name} reads Agent A's policy file: {lit!r}"
