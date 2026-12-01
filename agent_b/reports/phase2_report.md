# Agent B — Phase 2 report (skeleton + gating tests)

**Date:** 2026-12-01 · **Status:** complete · **Tests:** 16 passed, 1 skipped

## Layout

```
agent_b/
  scripts/    config.py env.py agent_a_shared.py memory.py features.py
              trimmers.py esm_trimmer.py decide.py llm_client.py rag.py
              tree_eval.py simulate.py train.py verify_tools.py
  tests/      test_column_subset.py test_import_boundary.py
              test_do_nothing.py test_split_leakage.py conftest.py
  results/    tool_versions.txt
  reports/    phase0_plan.md phase2_report.md
  env/        agentb_env.yml            (the exact env spec)
  tools/      (optional BMGE jar)
knowledge/sim_trim_policy.json           (Agent B's own policy file)
```

## The three gating tests (all passing)

| test | what it enforces | result |
|---|---|---|
| `test_column_subset.py` | every trimmer returns a **column subset** (same rows/names/order, no residue moves); also proves the checker catches a moved residue and an extra column | 4 passed, 1 skipped (`esm_trim` is a no-op until Phase 5) |
| `test_import_boundary.py` | Agent B imports **no** Agent A decision module (`learned_policy`, `pipeline_loop`, `ai_controller`, `llm_core`, `rag_retrieve`), only the allow-listed utility layer via `agent_a_shared`; `decide()` never imports `tree_eval` and has **no tree argument**; Agent A's policy file is never read | 5 passed |
| `test_do_nothing.py` | `none` is the identity (output ≡ Agent A's alignment, byte for byte) and the default decision without a trained model | 2 passed |
| `test_split_leakage.py` | splits are by `source_family`, no family in two splits, `sabre` stays TEST-ONLY | 3 passed |

## Decision layer (as it stands)

`decide(alignment, fasta_text="", family=None, use_llm=True, use_rag=True)`
→ `{"action", "reason", "predicted_gain", "margin", "features", "confidence"}`

- features: observable-only (gap profile, conservation, run structure) + optional
  RAG aggregates (leave-one-family-out) + one LLM feature (`qwen3.5:4b` opinion)
- no trained model yet → the action is always `none` (never trim blind)
- the margin (predicted gain must beat it) is tuned on dev in Phase 6

## RAG store

`agent_b/rag_store/trim_observations.jsonl` — plain JSONL, one record per
(family, replicate, action, features, score); built from train families only,
leave-one-family-out during training. Separate from Agent A's TOON/TF-IDF store.

## Not done yet (by design)

- `esm_trim` returns the input unchanged until the learned importance model
  exists (Phase 5/6) — no blind trimming
- BMGE's jar lives in the conda env; a jar in `agent_b/tools/` takes precedence
