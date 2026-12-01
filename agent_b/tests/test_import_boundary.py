"""Agent B must not import Agent A's decision layer.

Allowed: pure utility modules via agent_b.scripts.agent_a_shared
         (protein_embeddings, extended_metrics, feature_extract).
Forbidden: learned_policy, pipeline_loop, ai_controller, llm_core,
           rag_retrieve, and reading knowledge/bali_policy.json.
"""
import pathlib
import re

AGENT_B_DIR = pathlib.Path(__file__).resolve().parents[1]
PROJECT_ROOT = AGENT_B_DIR.parent

FORBIDDEN_MODULES = ("learned_policy", "pipeline_loop", "ai_controller",
                     "llm_core", "rag_retrieve", "knowledge_builder",
                     "build_knowledge")
# the brief: "Read REVIEW_BRIEF.md, HANDOFF.md, benchmark/sp_tc.py and
# benchmark/dataset_roles.py first and reuse their conventions" -> sp_tc is an
# explicitly shared utility (the SP/TC scorer), not a decision module.
ALLOWED_DIRECT = ("protein_embeddings", "extended_metrics", "feature_extract",
                   "sp_tc")


def _agent_b_sources():
    for p in sorted((AGENT_B_DIR / "scripts").glob("*.py")):
        yield p


def test_no_forbidden_imports():
    offenders = []
    for path in _agent_b_sources():
        text = path.read_text()
        for mod in FORBIDDEN_MODULES:
            if re.search(rf"^\s*(from|import)\s+{mod}\b", text, re.M):
                offenders.append(f"{path.name} imports {mod}")
    assert not offenders, "Agent B must not import Agent A's decision layer: " + \
        "; ".join(offenders)


def test_only_allowlisted_direct_imports():
    """Direct 'from scripts.<mod>' imports are only allowed for the util layer."""
    offenders = []
    for path in _agent_b_sources():
        for m in re.finditer(r"^\s*from\s+(?:scripts\.)?([a-z_]+)\s+import",
                             path.read_text(), re.M):
            mod = m.group(1)
            if mod in ALLOWED_DIRECT:
                continue
            if mod in ("os", "sys", "json", "math", "re", "random", "pathlib",
                       "tempfile", "subprocess", "requests", "collections",
                       "datetime", "statistics", "itertools", "functools",
                       "typing", "__future__", "shutil", "glob", "numpy",
                       "dendropy", "sklearn", "joblib"):
                continue
            offenders.append(f"{path.name}: {mod}")
    assert not offenders, f"unexpected imports: {offenders}"


def test_decide_does_not_import_tree_eval():
    """decide() must never reach the tree evaluator (label mode)."""
    text = (AGENT_B_DIR / "scripts" / "decide.py").read_text()
    assert "tree_eval" not in text, "decide.py must not import tree_eval"


def test_decide_signature_has_no_tree_argument():
    text = (AGENT_B_DIR / "scripts" / "decide.py").read_text()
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


def test_agent_a_policy_file_not_read():
    for path in _agent_b_sources():
        for lit in _code_strings(path):
            assert "bali_policy" not in lit, \
                f"{path.name} reads Agent A's policy file: {lit!r}"
