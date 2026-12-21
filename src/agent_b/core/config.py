"""Paths, seeds and environment names for Agent B (mirrors src/agent_a/core/config.py)."""
import os
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
AGENT_B_DIR = PROJECT_ROOT / "agent_b"
SCRIPTS_DIR = AGENT_B_DIR / "scripts"
TESTS_DIR = AGENT_B_DIR / "tests"
RESULTS_DIR = AGENT_B_DIR / "results"
REPORTS_DIR = AGENT_B_DIR / "reports"
TOOLS_DIR = AGENT_B_DIR / "tools"

# Agent B owns its own store and policy file (never Agent A's knowledge/)
RAG_DIR = pathlib.Path(os.environ.get("AGENTB_RAG_DIR") or (AGENT_B_DIR / "rag_store"))
# resolved at call time so AGENTB_POLICY overrides always win (tests, runs)
POLICY_FILE = pathlib.Path(os.environ.get("AGENTB_POLICY")
                           or (PROJECT_ROOT / "knowledge" / "sim_trim_policy.json"))


def policy_file() -> pathlib.Path:
    """Agent B's policy file (env override wins)."""
    return pathlib.Path(os.environ.get("AGENTB_POLICY") or POLICY_FILE)

# the tree folder (overridable so the dry run can use a scratch directory)
TREES_ROOT = pathlib.Path(os.environ.get("AGENTB_TREES_ROOT")
                           or (PROJECT_ROOT / "trainingTrees"))

# the conda env that holds the binaries (iqtree, bmge, trimal, mafft, muscle)
AI_ENV = os.environ.get("AGENTB_AI_ENV") or "AI"
TOOL_ENV = os.environ.get("AGENTB_TOOL_ENV") or "seqTools"

# ESM device: "" -> auto (GPU if it fits, else CPU), or "cuda" / "cpu"
ESM_DEVICE = os.environ.get("MSA_ESM_DEVICE") or ""

SEED = 42
"""Global seed.  Every component takes an explicit seed too (see
src/agent_b/training/train.py and tree_eval.py) so a run can be replayed."""

# the action set Agent B may choose from (agent_b/SPEC.md)
ACTIONS = ("none", "trimal_gappyout", "trimal_automated1", "bmge_default", "esm_trim")
DEFAULT_ACTION = "none"

# the trimmer may only fire when the predicted gain beats this margin;
# the margin is tuned on dev (Phase 6)
DEFAULT_MARGIN = 0.0


def ensure_dirs() -> None:
    for d in (RESULTS_DIR, REPORTS_DIR, TOOLS_DIR, RAG_DIR):
        d.mkdir(parents=True, exist_ok=True)
