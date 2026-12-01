"""Agent B — trimming decision for the MSA pipeline.

Agent A (alignment design, `scripts/`) is frozen: Agent B never imports its
decision layer (learned_policy / pipeline_loop / ai_controller / llm_core /
rag_retrieve) and never reads knowledge/bali_policy.json.  The only shared
code is the allow-listed *utility* layer re-exported by
`agent_b.scripts.agent_a_shared` (residue embeddings, extended metrics,
input features).  `agent_b/tests/test_import_boundary.py` enforces this.
"""

__all__ = ["config", "env", "memory", "features", "trimmers", "decide",
           "llm_client", "rag", "agent_a_shared"]
