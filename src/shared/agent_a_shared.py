"""The ONLY bridge from Agent B to Agent A's code.

Allowed: pure utility layers (residue embeddings, extended metrics, input
features) — the brief explicitly says to reuse the repo's ESM loading code.
Forbidden: Agent A's decision layer (learned_policy, pipeline_loop,
ai_controller, llm_core, rag_retrieve) and knowledge/bali_policy.json.
`agent_b/tests/test_import_boundary.py` enforces both directions.
"""
import os
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ALLOWED_AGENT_A_MODULES = (
    "protein_embeddings",   # ESM-2 loading + embeddings (brief: reuse it)
    "extended_metrics",    # gap/identity/hill metrics of an alignment
    "feature_extract",      # input features
)


def residue_embeddings(fasta_text: str):
    """ESM-2 residue embeddings (Agent A's loader, CPU fallback aware)."""
    if os.environ.get("MSA_ESM_DEVICE") is None:
        os.environ.setdefault("MSA_ESM_DEVICE", "")
    from shared.protein_embeddings import compute_residue_embeddings  # noqa: E402
    return compute_residue_embeddings(fasta_text)


def residue_probabilities(fasta_text: str):
    """ESM-2 per-residue probabilities (MLM head) via Agent A's loader."""
    from shared.protein_embeddings import compute_residue_probabilities  # noqa: E402
    return compute_residue_probabilities(fasta_text)


def extended_metrics(alignment: str) -> dict:
    """gap/identity/conservation/hill metrics of an alignment."""
    from agent_a.core.extended_metrics import compute_extended_metrics  # noqa: E402
    return compute_extended_metrics(alignment)


def input_features(fasta_text: str) -> dict:
    """Input-only features (no reference, no probe alignment)."""
    from agent_a.core.feature_extract import input_features as _f  # noqa: E402
    return _f(fasta_text)
